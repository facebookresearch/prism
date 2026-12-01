# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.session` on a real temporary directory, run through `run_job` or the
scenario's public methods: the params rules, the compact plans of steady steps,
phase ops and bytes, what verify finds, the sharing levels and their checks, role
roots, agent processes, step timing, teardown, probes, episodes, the parts of a
steady step, and the setup fsyncs a cold startup needs. Planted faults on the shared
tree, an ESTALE, an ENOENT, a torn read, or a read that mixes versions, reach its
checks."""

import ctypes
import errno
import functools
import hashlib
import itertools
import json
import mmap
import multiprocessing
import os
import platform
import random
import re
import resource
import select
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
import tracemalloc
from array import array
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, NamedTuple, NoReturn, Protocol, get_args
from unittest.mock import patch

import pytest
from check_scenario import run_case
from pydantic import ValidationError
from support.fakes import TickingClock, cut_scan, fail_scan, stale_lookups, untyped_scan
from support.features import needs
from support.forked import in_fork
from support.mounts import other_mount, rank_mounts, runner_mounts
from support.planted import run_ranks
from support.profiles import small_tree_doc, think_doc
from support.raises import (
    AFTER_PHASE,
    EMFILE_WORDS,
    LATER,
    fail_after_phase,
    fail_on_call,
    later_error,
    later_words,
)
from support.ranks import HANG_S, RankGone, drop_rank, run_process_ranks
from support.ranks import run_thread_ranks as run_rank_threads
from support.readdir import PositionalReaddir
from support.syncs import git_flushes, needs_git_flushes, synced_writes
from test_workers import plant_end

from prism_bench import runner
from prism_bench.cli import main
from prism_bench.clock import FakeClock
from prism_bench.dist.comm import LocalComm, RankLost
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    ScenarioError,
    StepFailed,
    UsageError,
)
from prism_bench.evidence import known_allocation
from prism_bench.hostfiles import host_value
from prism_bench.measure import RankPhase, Recorder
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord
from prism_bench.runner import run_job
from prism_bench.scenarios import agent, cpu, reposhape, workers, workflow
from prism_bench.scenarios.access import OpClass
from prism_bench.scenarios.agent import (
    AgentSession,
    AgentSessionParams,
    Share,
    memory_picks,
    probe_op,
    probe_picks,
    share_path,
)
from prism_bench.scenarios.base import Mount, PhaseSpec, RunContext, workload_for
from prism_bench.scenarios.child import ChildFailed, ChildTally
from prism_bench.scenarios.cpu import (
    CpuMax,
    cpu_max,
    node_cpu,
    rusage_delta,
)
from prism_bench.stats import lag_summary
from prism_bench.storage import clientstats, posix
from prism_bench.storage import faults as faults_module
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import CachePolicy, Prepared, prepare
from prism_bench.storage.faults import Fault, classify, exists_listed, listed_names
from prism_bench.storage.posix import IoError
from prism_bench.verdict import Failure, Held, fold, merge, outcome

PARAMS = {
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
    "iterations": 3,
    "search_files": 2,
    "edit_files": 2,
    "peer_reads": 0,
    "keep": True,
}
# One agent copies the 10000-byte tree, then runs 3 steps that each read 2000 bytes,
# rewrite 2000, and append one 256-byte note.
ONE_AGENT = [("startup", 1, 10000), ("steady", 3, 12768)]
TWO_AGENTS = [("startup", 2, 20000), ("steady", 6, 25536)]
GIT = {"start_method": "git_worktree"}
COMMITTED_EPISODES = {**GIT, "commit": True, "cleanup": True, "episodes": 2}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="no git")
needs_copy_file_range = needs(os, "copy_file_range")


def checks_of(record: dict[str, Any]) -> list[list[Any]]:
    """Return each semantics check of `record` as `[property, promised, checked,
    violations]`."""
    return [
        [c["property"], c["promised"], c["checked"], c["violations"]]
        for c in record["semantics"]
    ]


class Session(NamedTuple):
    """One run's exit code and record, its raw doc directory, and its run directory."""

    code: int
    record: dict[str, Any]
    raw_dir: Path
    run: Path

    def phases(self) -> list[tuple[str, int, int]]:
        return [(p["name"], p["ops"], p["bytes"]) for p in self.record["phases"]]

    def checks(self) -> list[list[Any]]:
        return checks_of(self.record)

    def raw(self, phase: str) -> dict[str, Any]:
        doc: dict[str, Any] = json.loads(
            (self.raw_dir / f"r0-{phase}.json").read_text()
        )
        return doc


def run_session(base: Path, extra: dict[str, Any], **job: Any) -> Session:
    """Run `agent.session` with `PARAMS` and `extra` at 1 rank on `base/target`,
    with its output in `base/out`; `job` goes to `run_job`."""
    target, out = base / "target", base / "out"
    target.mkdir(parents=True, exist_ok=True)
    code = run_job(
        "agent.session", str(target), {**PARAMS, **extra}, out, environ={}, **job
    )
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    run_id = record["run_id"]
    return Session(
        code, record, out / f"{run_id}-agent", target / "prism-agent" / run_id
    )


def before_verify(
    monkeypatch: pytest.MonkeyPatch, fault: Callable[[Path], None]
) -> None:
    """Call `fault` with the run directory between the last phase and verify."""
    verify = AgentSession.verify

    def fault_then_verify(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        fault(ctx.target / "prism-agent" / ctx.run_id)
        verify(self, ctx, params)

    monkeypatch.setattr(AgentSession, "verify", fault_then_verify)


def before_phase(
    monkeypatch: pytest.MonkeyPatch, name: str, fault: Callable[[Path], None]
) -> None:
    """Call `fault` with the run directory before the first phase named `name`."""
    run_phase = AgentSession.run_phase
    planted = False

    def fault_then_run(
        self: AgentSession,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
    ) -> None:
        nonlocal planted
        if phase.name == name and not planted:
            planted = True
            fault(ctx.target / "prism-agent" / ctx.run_id)
        run_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(AgentSession, "run_phase", fault_then_run)


SetupResult = tuple[AgentSession, RunContext]


class StepOrder(Protocol):
    def __call__(
        self,
        calls: Sequence[Callable[[], SetupResult]],
        envs: Sequence[Mapping[str, str]] = (),
    ) -> list[SetupResult]: ...


def set_up(
    tmp_path: Path,
    params: AgentSessionParams,
    rank: int = 0,
    world: int = 1,
    late_ns: int = 0,
    alone: bool = False,
) -> tuple[AgentSession, RunContext]:
    """Set up `rank` of `world` in this process over a `LocalComm`, as run id r1 in
    `tmp_path`, with a `FakeClock` that each sleep advances `late_ns` past its end.
    With `alone` the rank is the only one on its node."""
    env = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": str(world), "PRISM_RDZV": "h:1"}
    if alone:
        env |= {"PRISM_LOCAL_RANK": "0", "PRISM_LOCAL_WORLD_SIZE": "1"}
    clock = FakeClock()
    ctx = RunContext(
        RankContext.resolve(env if world > 1 else {}),
        LocalComm(),
        clock,
        lambda ns: clock.advance(ns + late_ns),
        tmp_path,
        "r1",
    )
    scenario = AgentSession()
    scenario.setup(ctx, params)
    return scenario, ctx


@pytest.fixture
def in_step_order(monkeypatch: pytest.MonkeyPatch) -> Iterator[StepOrder]:
    """Yield `run`, which sets ranks up in the order a run takes its steps: every
    call takes each `RunContext.step` before any call goes past it.

    Run each set_up call on its own daemon thread, one at a time from call 0.
    Patch RunContext.step while the calls run. When the real step returns or raises,
    pass the turn to the next unfinished call, wrapping in call order. Wait until
    the turn comes back. A call also passes the turn when it returns or raises.
    On each turn, apply its optional envs with monkeypatch.setenv for pytest to undo.
    Raise AssertionError if the calls hang past HANG_S. Return results in call
    order or re-raise the first exception in that order.

    Park each thread on an event until fixture teardown, then release and join
    the threads within HANG_S. A child forked by Workers.start sets
    PR_SET_PDEATHSIG and gets SIGKILL when its forking thread ends
    (workers.become_worker, prctl(2)).
    """
    release = threading.Event()
    threads: list[threading.Thread] = []

    def run(
        calls: Sequence[Callable[[], SetupResult]],
        envs: Sequence[Mapping[str, str]] = (),
    ) -> list[SetupResult]:
        turns = deque(range(len(calls)))
        changed = threading.Condition()
        results: dict[int, SetupResult] = {}
        errors: dict[int, BaseException] = {}
        real_step: Callable[..., object] = RunContext.step

        def wait_turn(i: int) -> None:
            with changed:
                changed.wait_for(lambda: not turns or turns[0] == i)
                assert turns, "a set_up hung"
            if envs:
                for key, value in envs[i].items():
                    monkeypatch.setenv(key, value)

        def step(ctx: RunContext, *args: object, **kwargs: object) -> object:
            try:
                return real_step(ctx, *args, **kwargs)
            finally:
                with changed:
                    assert turns, "a set_up hung"
                    i = turns[0]
                    turns.rotate(-1)
                    changed.notify_all()
                wait_turn(i)

        def call(i: int) -> None:
            try:
                wait_turn(i)
                results[i] = calls[i]()
            except BaseException as error:  # noqa: BLE001, re-raise on the test thread
                errors[i] = error
            finally:
                with changed:
                    if turns:
                        turns.popleft()
                        changed.notify_all()
                release.wait()

        deadline = time.monotonic() + HANG_S
        with patch.object(RunContext, "step", step):
            for i in range(len(calls)):
                thread = threading.Thread(target=call, args=(i,), daemon=True)
                thread.start()
                threads.append(thread)
            with changed:
                if not changed.wait_for(
                    lambda: not turns, timeout=max(0.0, deadline - time.monotonic())
                ):
                    turns.clear()
                    changed.notify_all()
                    raise AssertionError("a set_up hung")

        if errors:
            raise errors[min(errors)]
        return [results[i] for i in range(len(calls))]

    yield run
    release.set()
    deadline = time.monotonic() + HANG_S
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))


def run_phase(
    scenario: AgentSession,
    ctx: RunContext,
    params: AgentSessionParams,
    name: str,
    during: Callable[[], None] = lambda: None,
) -> RankPhase:
    """Run the phase `name` of a `set_up` scenario between the counter reads it
    passed to `read_around`, with `during` called in the window, then the calls
    it deferred, as the runner does after `t1`, with no `/proc/stat` texts, and
    return what its rank timed."""
    [phase] = [p for p in scenario.phases(params) if p.name == name]
    clock = ctx.clock
    before = {k: read() for k, read in ctx.counters.items()}
    rec = Recorder(
        clock, rank=ctx.rank.rank, name=name, kind=phase.kind, t0_ns=clock.now_ns()
    )
    scenario.run_phase(phase, ctx, params, rec)
    during()
    done = rec.finish(clock.now_ns())
    ctx.proc_stat[name] = (None, None)
    ctx.counter_reads[name] = {k: (v, ctx.counters[k]()) for k, v in before.items()}
    for call in ctx.deferred_calls:
        call()
    ctx.deferred_calls.clear()
    return done


def flip_byte(tree: Path) -> None:
    # Step 2 edits f00000005 under seed 0 (measured, Python 3.12.15).
    flip_byte_at(tree / "d0000" / "f00000005")


def flip_byte_at(path: Path, index: int = 0) -> None:
    data = bytearray(path.read_bytes())
    data[index] ^= 0xFF
    path.write_bytes(data)


def tear_note(run: Path) -> None:
    os.truncate(run / "notes" / "r00000.log", 700)


def rewrite_note(run: Path) -> None:
    path = run / "notes" / "r00000.log"
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(data)


def rewrite_last_note(run: Path) -> None:
    path = run / "notes" / "r00000.log"
    data = bytearray(path.read_bytes())
    # Step 2's note is the last of 3 notes of 256 bytes.
    data[2 * 256 + 20] ^= 0xFF
    path.write_bytes(data)


def leave_workspace(run: Path) -> None:
    (run / "rank0" / "ws").mkdir()
    (run / "rank0" / "ws" / ".nfs0000000000000001").touch()


def duplicate_note(run: Path) -> None:
    path = run / "notes" / "r00000.log"
    data = path.read_bytes()
    path.write_bytes(data + data[-256:])


def drop_commit(run: Path) -> None:
    git_dir = f"--git-dir={run / 'repo.git'}"
    workflow.run_git(git_dir, "update-ref", "refs/heads/agent-r0", "agent-r0~1")


def add_commit(run: Path) -> None:
    ws = str(run / "rank0" / "ws")
    who = ("-c", "user.name=t", "-c", "user.email=t@localhost")
    workflow.run_git("-C", ws, *who, "commit", "-q", "--allow-empty", "-m", "x")


def tear_append(run: Path) -> None:
    with open(run / "shared" / "ws" / "d0000" / ".p-append", "ab") as fh:
        fh.write(b"t" * 100)


def duplicate_append(run: Path) -> None:
    path = run / "shared" / "ws" / "d0000" / ".p-append"
    data = path.read_bytes()
    path.write_bytes(data + data[:256])


def drop_append(run: Path) -> None:
    path = run / "shared" / "ws" / "d0000" / ".p-append"
    path.write_bytes(path.read_bytes()[:-256])


def triple_append(run: Path) -> None:
    path = run / "shared" / "ws" / "d0000" / ".p-append"
    path.write_bytes(path.read_bytes() * 3)


def stray_append(run: Path) -> None:
    path = run / "shared" / "ws" / "d0000" / ".p-append"
    path.write_bytes(path.read_bytes() + bytes(300))


def stray_chunk(run: Path) -> None:
    path = run / "shared" / "ws" / "d0000" / ".p-append"
    path.write_bytes(path.read_bytes() + bytes(256))


def stray_first(run: Path) -> None:
    path = run / "shared" / "ws" / "d0000" / ".p-append"
    path.write_bytes(bytes(256) + path.read_bytes())


PROBES = {"probes": ["stat", "create", "unlink", "read", "append", "grep"]}


@pytest.mark.parametrize(
    ("extra", "fault", "message"),
    [
        pytest.param(
            {},
            lambda run: flip_byte(run / "rank0" / "ws"),
            "{run}/rank0/ws/d0000/f00000005 differs from the tree with the replayed "
            "edits (blake2b)",
            id="edited-byte",
        ),
        pytest.param(
            {},
            tear_note,
            "{run}/notes/r00000.log holds 700 bytes, not 3 notes of 256",
            id="torn-note",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            {},
            duplicate_note,
            "{run}/notes/r00000.log holds 1024 bytes, not 3 notes of 256",
            id="extra-note",
        ),
        pytest.param(
            {},
            rewrite_note,
            "{run}/notes/r00000.log has another note than step 0 wrote",
            id="rewritten-note",
        ),
        pytest.param(
            {},
            rewrite_last_note,
            "{run}/notes/r00000.log has another note than step 2 wrote",
            id="rewritten-last-note",
        ),
        pytest.param(
            {"start_method": "hardlink"},
            lambda run: flip_byte(run / "src"),
            "{run}/src/d0000/f00000005 differs from the tree manifest (blake2b)",
            id="written-through",
        ),
        pytest.param(
            {"cleanup": True},
            leave_workspace,
            "{run}/rank0/ws is left after cleanup, holding .nfs0000000000000001",
            id="cleanup-leftover",
        ),
        # The tree's commit plus one per step is 4 for 3 steps.
        pytest.param(
            {**GIT, "commit": True},
            drop_commit,
            "{run}/repo.git branch agent-r0 has 3 commits, not 4",
            id="commit-dropped",
            marks=[needs_git, pytest.mark.integration],
        ),
        pytest.param(
            {**GIT, "commit": True, "cleanup": True},
            drop_commit,
            "{run}/repo.git branch agent-r0 has 3 commits, not 4",
            id="commit-dropped-after-cleanup",
            marks=[needs_git, pytest.mark.integration],
        ),
        pytest.param(
            COMMITTED_EPISODES,
            drop_commit,
            "{run}/repo.git branch agent-r0 has 6 commits, not 7",
            id="commit-dropped-after-two-episodes",
            marks=needs_git,
        ),
        pytest.param(
            {**GIT, "commit": True},
            add_commit,
            "{run}/repo.git branch agent-r0 has 5 commits, not 4",
            id="commit-added",
            marks=[needs_git, pytest.mark.integration],
        ),
        pytest.param(
            {**PROBES, "agents_per_rank": 2, "share": "tree"},
            tear_append,
            "append_atomic violated 1 of 2, first {run}/shared/ws/d0000/.p-append",
            id="torn-append",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_verify(
    extra: dict[str, Any],
    fault: Callable[[Path], None],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify replays the seeded steps and exits 4 with kind `verify_mismatch` on what
    the steps did not write, naming it. Cleanup removes an agent's worktree but
    not its branch, so the branch's commits are judged after cleanup too. Each case
    runs an agent.session job on one rank. Its `torn-note` case took over 2 s in a
    floor-check run on CI and its `commit-added`, `commit-dropped-after-cleanup`,
    `commit-dropped`, and `torn-append` cases took 1.5 s or more in each of two local
    2-CPU runs, so they run with the integration tests."""
    before_verify(monkeypatch, fault)

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": message.format(run=s.run),
            "rank": 0,
            "capability": None,
        },
    )


def after_setup(
    monkeypatch: pytest.MonkeyPatch, fault: Callable[[Path], None], *, rank: int = 0
) -> None:
    """Call `fault` on `rank` with the run directory between setup and the first
    phase."""
    setup = AgentSession.setup

    def setup_then_fault(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        setup(self, ctx, params)
        if ctx.rank.rank == rank:
            fault(ctx.target / "prism-agent" / ctx.run_id)

    monkeypatch.setattr(AgentSession, "setup", setup_then_fault)


def flip_member_byte(run: Path) -> None:
    archive = run / "source.tar"
    with tarfile.open(archive) as tar:
        at = tar.getmember("d0000/f00000000").offset_data
    data = bytearray(archive.read_bytes())
    data[at] ^= 0xFF
    archive.write_bytes(data)


def flip_on_start(monkeypatch: pytest.MonkeyPatch, file: str, episode: int = 0) -> None:
    """Wrap `AgentSession._start` so that once the real start returns, it flips
    byte 0 of `<target>/prism-agent/<run_id>/<file>` when that path is in the
    start's view and the start's episode is `episode`."""
    start = AgentSession._start

    def corrupt_copy(
        self: AgentSession,
        ctx: RunContext,
        params: AgentSessionParams,
        ws: str,
        view: Sequence[str],
        buf: AlignedBuffer,
        start_episode: int,
        children: ChildTally,
    ) -> list[int] | None:
        moved = start(self, ctx, params, ws, view, buf, start_episode, children)
        path = f"{ctx.target}/prism-agent/{ctx.run_id}/{file}"
        if path in view and start_episode == episode:
            flip_byte_at(Path(path))
        return moved

    monkeypatch.setattr(AgentSession, "_start", corrupt_copy)


@pytest.mark.integration
def test_agent_verify_names_the_source_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source file broken before startup reaches rank 0's workspace copy, and
    verify names the source file, which it judges before any copy, so the
    copy's finding counts under the source's words. Startup must report rank 1's
    copy before its first steady step edits the file. It runs agent.session on
    thread ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""
    after_setup(
        monkeypatch, lambda run: flip_byte_at(run / "src" / "d0000" / "f00000000")
    )

    codes, record = run_thread_ranks(2, tmp_path, {})

    run = tmp_path / "target" / "prism-agent" / record["run_id"]
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {
            "kind": "verify_mismatch",
            "message": f"{run}/src/d0000/f00000000 differs from the tree manifest "
            "(blake2b); rank 1 also failed, verify_mismatch: "
            f"{run}/rank1/ws/d0000/f00000000 differs from the tree with the "
            "replayed edits (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.integration
def test_source_damage_leads_with_a_lower_ranks_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source file has a flipped byte before startup. The setup rank names only
    the source for the damage there and in its agent's copy. Rank 0 names its
    own copy, which leads the record. It runs agent.session on thread ranks, so
    it runs with the integration tests."""
    after_setup(
        monkeypatch,
        lambda run: flip_byte_at(run / "src" / "d0000" / "f00000005"),
        rank=1,
    )

    codes, record = run_thread_ranks(2, tmp_path, {"setup_rank": 1})

    run = tmp_path / "target" / "prism-agent" / record["run_id"]
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {
            "kind": "verify_mismatch",
            "message": f"{run}/rank0/ws/d0000/f00000005 differs from the tree with "
            "the replayed edits (blake2b); rank 1 also failed, verify_mismatch: "
            f"{run}/src/d0000/f00000005 differs from the tree manifest (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


def test_agent_verify_checks_source_tar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `untar` verify reads `source.tar` back before any workspace, so it
    names the archive's member, and the workspace copy's finding counts under
    its words."""
    after_setup(monkeypatch, flip_member_byte)

    s = run_session(tmp_path, {"start_method": "untar"})

    error = s.record["error"]
    assert (s.code, error["kind"]) == (4, "verify_mismatch")
    assert error["message"] == (
        f"{s.run}/source.tar member d0000/f00000000 differs from the tree manifest "
        "(blake2b)"
    )


@pytest.mark.parametrize(
    ("extra", "file", "planted_episode"),
    [
        ({}, "rank0/ws/d0000/f00000005", 0),
        (
            {"share": "dir", "agents_per_rank": 2},
            "shared/ws/d0000/a00001-f00000000",
            0,
        ),
        ({"share": "tree"}, "shared/ws/d0000/f00000005", 0),
        (
            {"share": "tree", "share_group": 1, "agents_per_rank": 2},
            "shared/g00001/ws/d0000/f00000000",
            0,
        ),
        ({"share": "file", "search_files": 0}, "shared/ws/d0000/f00000000", 0),
        ({"episodes": 2, "cleanup": True}, "rank0/ws/d0000/f00000007", 1),
    ],
    ids=["private", "dir", "tree", "groups", "file", "episode"],
)
def test_startup_checks_workspace_before_steady(
    extra: dict[str, Any],
    file: str,
    planted_episode: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The test flips a byte in a private or shared workspace file when `_start`
    returns. Startup reports the mismatch before the first steady step edits it,
    including in agent 1's tagged copy under `share=dir`, a later group's shared
    tree, and the second episode's startup. Under `share=file`, `search_files=0`
    makes the first steady step replace file 0 without reading it first."""
    flip_on_start(monkeypatch, file, planted_episode)

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{s.run}/{file} differs from the tree with the replayed "
            "edits (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("extra", "owner", "helper", "match", "message"),
    [
        pytest.param(
            {},
            agent,
            "read_digest_and_close",
            lambda p: p.endswith("/rank0/ws/d0000/f00000003"),
            "startup faults: read EIO 1, first startup: read of "
            "{run}/rank0/ws/d0000/f00000003 raised EIO; "
            "10 of 10 read-backs, 19 of 20 files checked",
            id="workspace",
        ),
        pytest.param(
            {},
            workflow,
            "read_digest_and_close",
            lambda p: p.endswith("/src/d0000/f00000003"),
            "startup faults: read EIO 1, first startup: read of "
            "{run}/src/d0000/f00000003 raised EIO; "
            "10 of 10 read-backs, 19 of 20 files checked",
            id="source",
        ),
        pytest.param(
            {"start_method": "untar"},
            workflow,
            "read_and_close",
            lambda p: p.endswith("/source.tar"),
            "startup faults: read EIO 1, first startup: read of "
            "{run}/source.tar raised EIO; "
            "10 of 10 read-backs, 10 of 10 files, 0 of 1 archives checked",
            id="archive",
        ),
        pytest.param(
            {"start_method": "git_worktree"},
            agent,
            "read_digest_and_close",
            lambda p: "/repo.git/objects/" in p,
            "startup faults: read EIO 1, first startup: read of {object_path} "
            "raised EIO; 10 of 10 read-backs, 22 of 23 files checked",
            id="object",
            marks=needs_git,
        ),
    ],
)
def test_startup_reports_read_fault(
    extra: dict[str, Any],
    owner: ModuleType,
    helper: str,
    match: Callable[[str], bool],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first read of a workspace or source file, archive, or git object meets
    EIO. Startup reports an IO error on rank 0 and names the file."""
    reads = fail_on_call(monkeypatch, owner, helper, 1, "fault", match)

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": message.format(run=s.run, object_path=reads[0]),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("owner", "path"),
    [(agent, "rank0/ws/d0000/f00000003"), (workflow, "src/d0000/f00000003")],
    ids=["workspace", "source"],
)
def test_startup_read_fault_leads_the_same_verify_fault(
    owner: ModuleType, path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every digest read of a workspace or source file meets EIO. The run reports
    startup's `io_error` first and names verify's `scenario_error` after it."""
    digest: Callable[[str], tuple[bytes | Fault, Fault | None]] = (
        owner.read_digest_and_close
    )

    def fail_read(p: str) -> tuple[bytes | Fault, Fault | None]:
        if p.endswith(path):
            return Fault("read", "EIO", p), None
        return digest(p)

    monkeypatch.setattr(owner, "read_digest_and_close", fail_read)

    s = run_session(tmp_path, {})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": "startup faults: read EIO 1, first startup: read of "
            f"{s.run}/{path} raised EIO; 10 of 10 read-backs, 19 of 20 files checked; "
            "rank 0 also failed, scenario_error: verify faults: read EIO 1, "
            f"first verify: read of {s.run}/{path} raised EIO; 20 of 21 files checked",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("extra", "owner", "kind", "match", "flipped", "message"),
    [
        pytest.param(
            {},
            workflow,
            "EMFILE",
            lambda p: p.endswith("/src/d0000/f00000000"),
            "rank0/ws/d0000/f00000005",
            "{run}/rank0/ws/d0000/f00000005 differs from the tree with the "
            "replayed edits (blake2b); rank 0 also failed, scenario_error: "
            "open of {run}/src/d0000/f00000000 "
            f"{EMFILE_WORDS}",
            id="source-emfile",
        ),
        pytest.param(
            {},
            workflow,
            "fault",
            lambda p: p.endswith("/src/d0000/f00000000"),
            "rank0/ws/d0000/f00000005",
            "{run}/rank0/ws/d0000/f00000005 differs from the tree with the "
            "replayed edits (blake2b); startup faults: read EIO 1, first startup: "
            "read of {run}/src/d0000/f00000000 raised EIO; "
            "10 of 10 read-backs, 19 of 20 files checked",
            id="source-eio",
        ),
        pytest.param(
            {"share": "tree", "share_group": 1, "agents_per_rank": 2},
            agent,
            "EMFILE",
            lambda p: "/shared/g00000/ws/" in p,
            "shared/g00001/ws/d0000/f00000000",
            "{run}/shared/g00001/ws/d0000/f00000000 differs from the tree with "
            "the replayed edits (blake2b); rank 0 also failed, scenario_error: "
            "open of {run}/shared/g00000/ws/d0000/f00000000 "
            f"{EMFILE_WORDS}",
            id="groups-emfile",
        ),
        pytest.param(
            {"share": "tree", "share_group": 1, "agents_per_rank": 2},
            agent,
            "fault",
            lambda p: "/shared/g00000/ws/" in p,
            "shared/g00001/ws/d0000/f00000000",
            "{run}/shared/g00001/ws/d0000/f00000000 differs from the tree with "
            "the replayed edits (blake2b); startup faults: read EIO 1, first startup: "
            "read of {run}/shared/g00000/ws/d0000/f00000000 raised EIO; "
            "20 of 20 read-backs, 19 of 20 files checked",
            id="groups-eio",
        ),
    ],
)
def test_startup_judges_each_workspace_after_an_earlier_fault(
    extra: dict[str, Any],
    owner: ModuleType,
    kind: str,
    match: Callable[[str], bool],
    flipped: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reread after startup meets EMFILE or EIO on its first read of the source
    or the first group's shared tree. A copy that a first steady step edits has a
    flipped byte. The run reports that copy as `verify_mismatch` with the read's
    error after it."""
    fail_on_call(monkeypatch, owner, "read_digest_and_close", 1, kind, match)
    flip_on_start(monkeypatch, flipped)

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": message.format(run=s.run),
            "rank": 0,
            "capability": None,
        },
    )


def test_startup_reports_short_read_before_source_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test truncates a source file after setup. Startup reports the short
    workspace read first and verify names the damaged source file after it."""
    after_setup(monkeypatch, lambda run: os.truncate(run / "src/d0000/f00000003", 500))

    s = run_session(tmp_path, {})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"agent 0 startup read {s.run}/rank0/ws/d0000/f00000003: "
            "500 of 1000 bytes; rank 0 also failed, verify_mismatch: "
            f"{s.run}/src/d0000/f00000003 differs from the tree manifest (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("missing", "words"),
    [
        pytest.param(
            False,
            "ends its tar stream at offset 15872, where its end blocks and "
            "padding end at 20480",
            id="lost-end-blocks",
        ),
        pytest.param(True, "is missing", id="missing"),
    ],
)
def test_agent_verify_judges_the_tail_and_presence_of_source_tar(
    missing: bool, words: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify reports a source.tar that lost its end blocks or is missing."""
    damaged: list[Path] = []

    def damage(run: Path) -> None:
        archive = run / "source.tar"
        if missing:
            archive.unlink()
        else:
            with tarfile.open(archive) as tar:
                last = tar.getmembers()[-1]
            os.truncate(archive, last.offset_data + ((last.size + 511) // 512) * 512)
        damaged.append(archive)

    before_verify(monkeypatch, damage)

    s = run_session(tmp_path, {"start_method": "untar"})

    assert damaged == [s.run / "source.tar"]
    error = s.record["error"]
    assert (s.code, error["kind"]) == (4, "verify_mismatch")
    assert error["message"] == f"{s.run}/source.tar {words}"


def truncate_object(path: Path) -> None:
    # Git writes its objects read-only.
    path.chmod(0o644)
    os.truncate(path, 1)


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(
    ("fault", "says"),
    [
        (truncate_object, "differs from the object git wrote in setup (blake2b)"),
        (os.unlink, "is missing, git wrote it in setup"),
    ],
    ids=["truncated", "deleted"],
)
def test_agent_verify_checks_repo_objects(
    fault: Callable[[Path], None],
    says: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `git_worktree` verify reads each object file git wrote in setup again,
    after the workspaces read them. Each case starts git children and took 1.5 s or
    more in each of two local 2-CPU runs, so it runs with the integration tests."""
    broken: list[Path] = []

    def break_object(run: Path) -> None:
        broken.append(min((run / "repo.git" / "objects").glob("??/*")))
        fault(broken[0])

    before_verify(monkeypatch, break_object)

    s = run_session(tmp_path, GIT)

    error = s.record["error"]
    assert (s.code, error["kind"]) == (4, "verify_mismatch")
    assert error["message"] == f"{broken[0]} {says}"


@needs_git
def test_a_failed_checkout_names_the_object_file_it_cannot_reach(
    tmp_path: Path,
) -> None:
    """A checkout that git failed raises the storage error of the first object
    file of setup, in path order, whose stat fails, whatever words git printed,
    and stays git's own error while each object file is there."""
    objects = tmp_path / "objects"
    first, second = objects / "04" / "13ee85", objects / "15" / "00e7bd"
    for path in (first, second):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"object")
    digests = {str(second): "b", str(first): "a"}
    with pytest.raises(ChildFailed) as failed:
        workflow.run_git("-C", str(tmp_path / "absent"), "status")
    assert agent._object_fault(failed.value, digests) is failed.value
    (objects / "04").rename(objects / ".04.moved")
    (objects / "04").write_bytes(b"")
    second.unlink()
    raised = agent._object_fault(failed.value, digests)
    assert (type(raised), raised.__cause__, vars(raised)["__notes__"]) == (
        IoError,
        failed.value,
        [f"stat of {first} raised ENOTDIR"],
    )


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(
    ("damage", "finding"),
    [
        pytest.param(
            "flipped",
            "differs from the object git wrote in setup (blake2b)",
            id="flipped",
        ),
        pytest.param(
            "truncated",
            "differs from the object git wrote in setup (blake2b)",
            id="truncated",
        ),
        pytest.param(
            "zeroed",
            "differs from the object git wrote in setup (blake2b)",
            id="zeroed",
        ),
        pytest.param("deleted", "is missing, git wrote it in setup", id="deleted"),
    ],
)
def test_failed_checkout_reports_wrong_object_data(
    damage: str, finding: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed first checkout names the damaged setup object and keeps git's error.
    It starts git children, and its flipped and zeroed cases took 1.5 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""
    broken: list[Path] = []

    def break_object(run: Path) -> None:
        obj = min((run / "repo.git" / "objects").glob("??/*"))
        broken.append(obj)
        if damage == "deleted":
            obj.unlink()
            return
        obj.chmod(0o644)
        size = obj.stat().st_size
        if damage == "flipped":
            flip_byte_at(obj, size // 2)
        elif damage == "truncated":
            os.truncate(obj, size // 2)
        else:
            obj.write_bytes(bytes(size))

    before_phase(monkeypatch, "startup", break_object)

    s = run_session(tmp_path, GIT)

    error = s.record["error"]
    assert (s.code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0)
    [obj] = broken
    assert error["message"].splitlines()[0] == (
        f"{obj} {finding}; rank 0 also failed, scenario_error: git -C {s.run}/rank0/ws "
        "reset --hard --quiet exited 128"
    )


@needs_git
def test_a_raise_in_the_object_judgment_keeps_its_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong data found in the first object still leads when the second read raises."""
    objects: list[Path] = []
    digest = agent._digest
    reads = 0

    def fail_digest(path: str) -> tuple[str | None | Fault, Fault | None]:
        nonlocal reads
        reads += 1
        if reads == 2:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, f"open of {path} raised EMFILE: planted"
            )
        return digest(path)

    def break_object(run: Path) -> None:
        objects.extend(
            Path(directory) / name
            for directory, _, names in os.walk(run / "repo.git" / "objects")
            for name in names
        )
        obj = objects[0]
        obj.chmod(0o644)
        flip_byte_at(obj, obj.stat().st_size // 2)
        monkeypatch.setattr(agent, "_digest", fail_digest)

    before_phase(monkeypatch, "startup", break_object)

    s = run_session(tmp_path, GIT)

    error = s.record["error"]
    assert (s.code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0)
    assert error["message"].splitlines()[0] == (
        f"{objects[0]} differs from the object git wrote in setup (blake2b); "
        f"rank 0 also failed, scenario_error: git -C {s.run}/rank0/ws "
        "reset --hard --quiet exited 128"
    )
    assert error["message"].endswith(
        f"; also failed, scenario_error: open of {objects[1]} raised EMFILE: planted"
    )


@pytest.mark.integration
@needs_git
def test_forked_agents_failed_checkout_reports_wrong_object_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed checkout by a forked agent still names the damaged setup object.
    It starts git children from forked worker processes and took about 1.5 s in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    broken: list[Path] = []

    def break_object(run: Path) -> None:
        obj = min((run / "repo.git" / "objects").glob("??/*"))
        broken.append(obj)
        obj.chmod(0o644)
        flip_byte_at(obj, obj.stat().st_size // 2)

    before_phase(monkeypatch, "startup", break_object)

    s = run_session(tmp_path, {**GIT, "agents_per_rank": 2})

    error = s.record["error"]
    assert (s.code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0)
    [obj] = broken
    assert error["message"].splitlines()[0] == (
        f"{obj} differs from the object git wrote in setup (blake2b); "
        f"rank 0 also failed, scenario_error: agent 0: git -C {s.run}/rank0/ws "
        "reset --hard --quiet exited 128"
    )


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(
    ("extra", "command"),
    [
        pytest.param(
            {"git_status": True},
            "status --porcelain --untracked-files=normal",
            id="git-status",
        ),
        pytest.param(
            {"commit": True},
            "-c gc.auto=0 -c user.name=prism -c user.email=prism@localhost "
            "commit -q --allow-empty -m s0",
            id="commit",
        ),
    ],
)
def test_failed_steady_git_child_reports_wrong_object_data(
    extra: dict[str, Any], command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed git command in steady names the damaged setup commit and keeps git's
    error. It starts git children and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    broken: list[Path] = []

    def break_commit(run: Path) -> None:
        repo = run / "repo.git"
        oid = (
            workflow.run_git(f"--git-dir={repo}", "rev-parse", "main").decode().strip()
        )
        obj = repo / "objects" / oid[:2] / oid[2:]
        broken.append(obj)
        obj.chmod(0o644)
        flip_byte_at(obj, obj.stat().st_size // 2)

    before_phase(monkeypatch, "steady", break_commit)

    s = run_session(tmp_path, {**GIT, **extra})

    error = s.record["error"]
    assert (s.code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0)
    [obj] = broken
    assert error["message"].splitlines()[0] == (
        f"{obj} differs from the object git wrote in setup (blake2b); "
        f"rank 0 also failed, scenario_error: git -C {s.run}/rank0/ws {command} exited 128"
    )


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(("syscall", "checked"), [("read", 23), ("close", 24)])
def test_agent_verify_object_fault_is_no_mismatch(
    syscall: str, checked: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO of the read of a repository object leaves that object unjudged, and
    an EIO of its close after a whole read leaves it judged: either fails the run
    with `scenario_error` naming the fault and how many of the 24 files verify
    checked, the 13 objects git wrote, the agent's 10 workspace files, and its
    notes, never with `verify_mismatch`. Each case starts git children and took 1.5 s
    or more in each of two local 2-CPU runs, so it runs with the integration tests."""
    faulted: list[str] = []
    digest = faults_module.read_digest_and_close

    def eio(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = digest(path)
        if faulted and faulted[0] != path or "/objects/" not in path:
            return got, shut
        faulted.append(path)
        if syscall == "read":
            return Fault("read", "EIO", path), None
        return got, Fault("close", "EIO", path)

    before_verify(
        monkeypatch,
        lambda run: monkeypatch.setattr(agent, "read_digest_and_close", eio),
    )

    s = run_session(tmp_path, GIT)

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": f"verify faults: {syscall} EIO 1, first verify: {syscall} of "
            f"{faulted[0]} raised EIO; {checked} of 24 files checked",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        # Each case breaks its rule and no rule checked before it.
        ({"git_status": True}, "git_status=true needs start_method=git_worktree"),
        ({"memory_files": 2}, "memory_files needs memory_scan=true"),
        ({"commit": True}, "commit=true needs start_method=git_worktree"),
        (
            {"commit": True, **GIT, "share": "dir"},
            (
                "commit=true needs share=private, since each agent commits on its own "
                "worktree branch"
            ),
        ),
        (
            {"commit": True, **GIT, "scratch_target": "/x"},
            "commit=true needs scratch_target=null",
        ),
        (
            {"share": "dir", "start_method": "untar"},
            (
                "share=dir needs start_method copy, copy_file_range, reflink, or "
                "hardlink, since untar and git cannot write agent-tagged names"
            ),
        ),
        (
            {"share": "file", "start_method": "hardlink"},
            (
                "share=file needs start_method=copy, since setup makes the shared tree "
                "once"
            ),
        ),
        ({"share_group": 2}, "share_group needs share other than private"),
        (
            {"scratch_target": "/x", "share": "dir"},
            "scratch_target needs share=private",
        ),
        (
            {"zipf_s": 1.1, "share": "file"},
            (
                "zipf_s > 0 needs share other than file, which sends every pick to one "
                "file"
            ),
        ),
        (
            {"search_files": 8, "edit_files": 3},
            "search_files + edit_files is 11, above num_files=10",
        ),
        ({"probes": ["read", "stat", "read", "stat"]}, "probes lists read twice"),
        (
            {"probes": ["unlink"]},
            "probes rename and unlink need create, which makes their names",
        ),
        (
            {"probes": ["rmdir"]},
            "probes rmdir needs mkdir, which makes its directories",
        ),
        (
            {"episodes": 2},
            (
                "episodes > 1 needs cleanup=true, since each wave starts from a fresh "
                "workspace"
            ),
        ),
        (
            {"cleanup": True, "share": "tree"},
            (
                "cleanup=true needs share=private; time unlinks in a shared directory "
                'with probes=["create","unlink"] under share=dir'
            ),
        ),
        (
            {"probes": ["stat"], "episodes": 2, "cleanup": True},
            "probes need episodes=1, since probe phases run once",
        ),
        (
            {"think_dist": "lognormal"},
            (
                "think_dist=lognormal needs think_sigma, the standard deviation of "
                "the log of the gaps, such as 0.91"
            ),
        ),
        ({"think_sigma": 0.91}, "think_sigma needs think_dist=lognormal"),
        (
            {"think_sigma": 0.91, "think_dist": "profile"},
            "think_sigma needs think_dist=lognormal",
        ),
        (
            {"edit_mode": "inplace", "start_method": "hardlink"},
            (
                "edit_mode=inplace needs a start_method other than hardlink, or "
                "scratch_target, since an edit in place would write through the link "
                "into the source tree"
            ),
        ),
        (
            {"walk": "readdir", **GIT, "git_status": True},
            (
                "walk=readdir needs git_status=false, since git status replaces the "
                "lstat pass"
            ),
        ),
        # Each case below breaks a rule and the one checked after it.
        (
            {"git_status": True, "memory_files": 2},
            "git_status=true needs start_method=git_worktree",
        ),
        ({"memory_files": 2, "commit": True}, "memory_files needs memory_scan=true"),
        (
            {"commit": True, "share": "dir"},
            "commit=true needs start_method=git_worktree",
        ),
        (
            {"commit": True, **GIT, "share": "dir", "scratch_target": "/x"},
            (
                "commit=true needs share=private, since each agent commits on its own "
                "worktree branch"
            ),
        ),
        (
            {"scratch_target": "/x", "share": "file", "zipf_s": 1.1},
            "scratch_target needs share=private",
        ),
        (
            {"zipf_s": 1.1, "share": "file", "search_files": 9},
            (
                "zipf_s > 0 needs share other than file, which sends every pick to one "
                "file"
            ),
        ),
        (
            {"search_files": 9, "probes": ["read", "read"]},
            "search_files + edit_files is 11, above num_files=10",
        ),
        ({"probes": ["unlink", "unlink"]}, "probes lists unlink twice"),
        (
            {"probes": ["unlink", "rmdir"]},
            "probes rename and unlink need create, which makes their names",
        ),
        (
            {"probes": ["rmdir"], "episodes": 2},
            "probes rmdir needs mkdir, which makes its directories",
        ),
        (
            {"cleanup": True, "share": "dir", "probes": ["stat"], "episodes": 2},
            (
                "cleanup=true needs share=private; time unlinks in a shared directory "
                'with probes=["create","unlink"] under share=dir'
            ),
        ),
        (
            {"probes": ["stat"], "episodes": 2, "cleanup": True, "think_sigma": 0.9},
            "probes need episodes=1, since probe phases run once",
        ),
        (
            {
                "edit_mode": "inplace",
                "start_method": "hardlink",
                "cleanup_errors": "count",
            },
            (
                "edit_mode=inplace needs a start_method other than hardlink, or "
                "scratch_target, since an edit in place would write through the link "
                "into the source tree"
            ),
        ),
        (
            {
                "walk": "readdir_shuffled",
                **GIT,
                "git_status": True,
                "cleanup_errors": "count",
            },
            (
                "walk=readdir_shuffled needs git_status=false, since git status "
                "replaces the lstat pass"
            ),
        ),
        ({"cleanup_errors": "count"}, "cleanup_errors=count needs cleanup=true"),
    ],
)
def test_params_rules(extra: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError) as err:
        AgentSessionParams.model_validate({**PARAMS, **extra})
    assert [e["msg"] for e in err.value.errors()] == [f"Value error, {message}"]


@pytest.mark.parametrize(
    ("share", "group", "path"),
    [
        pytest.param("private", None, "/r/rank3/ws/d0000/f00000005", id="private"),
        pytest.param("dir", None, "/r/shared/ws/d0000/a00003-f00000005", id="dir"),
        pytest.param("tree", None, "/r/shared/ws/d0000/f00000005", id="tree"),
        pytest.param("file", None, "/r/shared/ws/d0000/f00000005", id="file"),
        pytest.param("tree", 2, "/r/shared/g00001/ws/d0000/f00000005", id="tree-group"),
    ],
)
def test_share_path(share: Share, group: int | None, path: str) -> None:
    assert share_path("/r", share, group, 3, "d0000/f00000005") == path


def test_share_path_top_level() -> None:
    assert (
        share_path("/r", "dir", None, 3, ".gitignore")
        == "/r/shared/ws/a00003-.gitignore"
    )


@pytest.mark.parametrize(
    ("extra", "view", "searched", "edited"),
    [
        # Measured, Python 3.12.15; step 0 searches files 0 and 4 and edits 5 and 2.
        pytest.param(
            {"zipf_s": 1.1},
            "rank0/ws",
            ["d0000/f00000000", "d0000/f00000004"],
            [0, 1, 2, 5],
            id="zipf",
        ),
        pytest.param(
            {"share": "file"},
            "shared/ws",
            ["d0000/f00000000", "d0000/f00000000"],
            [0],
            id="file",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_picked_files(
    extra: dict[str, Any],
    view: str,
    searched: list[str],
    edited: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reads 11 and 12 are step 0's search, after the 10 of startup. An edit
    rewrites its file with new bytes, so the files of the agent's view that differ
    from the source are the files its steps picked to edit. Its `file` case runs an
    agent.session job on one rank and took over 2 s in a floor-check run on CI, so it
    runs with the integration tests."""
    read_full, reads = posix.read_full, list[str]()

    def logged(fd: int, buf: memoryview) -> int:
        reads.append(os.readlink(f"/proc/self/fd/{fd}"))
        return read_full(fd, buf)

    monkeypatch.setattr(agent, "read_full", logged)

    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    assert [os.path.relpath(r, s.run / view) for r in reads[10:12]] == searched
    src = s.run / "src"
    changed = [
        int(f.name[1:])
        for f in sorted(src.rglob("f*"))
        if f.read_bytes() != (s.run / view / f.relative_to(src)).read_bytes()
    ]
    assert changed == edited


def test_role_targets(tmp_path: Path) -> None:
    roles = {
        "workspace_target": "ws",
        "memory_target": "home",
        "scratch_target": "local",
    }
    for name in roles.values():
        (tmp_path / name).mkdir()
    extra = {k: str(tmp_path / v) for k, v in roles.items()}

    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    assert s.phases() == ONE_AGENT
    run_id = s.record["run_id"]
    home = tmp_path / "home" / "prism-agent" / run_id
    assert (home / "notes" / "r00000.log").stat().st_size == 768
    src = s.run / "src"
    ws = tmp_path / "ws" / "prism-agent" / run_id / "rank0" / "ws"
    local = tmp_path / "local" / "prism-agent" / run_id / "rank0" / "ws"
    tree = sorted(p.relative_to(src) for p in src.rglob("*") if p.is_file())
    assert sorted(p.relative_to(ws) for p in ws.rglob("*") if p.is_file()) == tree
    assert all((ws / rel).read_bytes() == (src / rel).read_bytes() for rel in tree)
    # Steps 0 to 2 of agent 0 edit files 2, 5, and 9 under seed 0.
    edited = sorted(str(p.relative_to(local)) for p in local.rglob("f*"))
    assert edited == ["d0000/f00000002", "d0000/f00000005", "d0000/f00000009"]
    mounts = s.raw("startup")["mounts"]
    assert sorted(mounts) == ["memory", "scratch", "workspace"]
    assert mounts["memory"]["path"] == str(home)


@pytest.fixture
def shm() -> Iterator[Path]:
    """A fresh directory on the tmpfs /dev/shm, removed after the test."""
    if not os.path.isdir("/dev/shm"):
        pytest.skip("no /dev/shm")
    mountinfo = Path("/proc/self/mountinfo").read_text()
    if posix.mount_entry(mountinfo, "/dev/shm").fs_type != "tmpfs":
        pytest.skip("/dev/shm is not a tmpfs")
    path = Path(tempfile.mkdtemp(dir="/dev/shm", prefix="prism-test-"))
    yield path
    shutil.rmtree(path)


def test_role_mounts(tmp_path: Path, shm: Path) -> None:
    """The startup raw doc names each role root's own filesystem."""
    s = run_session(tmp_path, {"memory_target": str(shm), "keep": False})

    assert s.code == 0, s.record["error"]
    mounts = s.raw("startup")["mounts"]
    assert mounts["scratch"] is None
    assert [
        (mounts[r]["path"], mounts[r]["fs_type"]) for r in ("workspace", "memory")
    ] == [
        (str(s.run), s.record["target"]["fs_type"]),
        (f"{shm}/prism-agent/{s.record['run_id']}", "tmpfs"),
    ]


@pytest.mark.parametrize(
    ("extra", "name"),
    [
        pytest.param({"share": "tree"}, "workspace_target", id="tree-workspace"),
        pytest.param(
            {"share": "file", "probes": ["append"], "probe_root": "memory"},
            "memory_target",
            id="file-memory-append",
        ),
    ],
)
def test_a_judged_role_off_the_target_mount_is_refused(
    extra: dict[str, Any], name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `tree` and `file` the checks of the shared files read the workspace,
    and those of the shared append files the memory, by what the `--target`
    mount promises, so a role target on another mount refuses the run in setup
    with exit 2, naming both mounts, before it makes anything there."""
    role = tmp_path / "role"
    role.mkdir()
    other = other_mount(monkeypatch, role)
    target = posix.mount_entry(Path("/proc/self/mountinfo").read_text(), str(tmp_path))

    s = run_session(tmp_path, {**extra, name: str(role), "keep": False})

    assert (s.code, s.record["error"], os.listdir(role)) == (
        2,
        {
            "kind": "context_conflict",
            "message": f"{name} {role} is on mount {other} (tmpfs), not on the "
            f"--target mount {target.mount_point} ({target.fs_type})",
            "rank": 0,
            "capability": None,
        },
        [],
    )


@pytest.mark.parametrize(
    "home", [pytest.param("home", id="set"), pytest.param(None, id="unset")]
)
def test_role_template(
    home: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Role templates expand from `os.environ`, which outside tests is the
    # environment the runner resolves the rank from.
    if home is None:
        monkeypatch.delenv("PRISM_TEST_HOME", raising=False)
    else:
        monkeypatch.setenv("PRISM_TEST_HOME", home)
    (tmp_path / "home").mkdir()

    s = run_session(tmp_path, {"memory_target": f"{tmp_path}/${{PRISM_TEST_HOME}}"})

    error = s.record["error"]
    if home is None:
        assert (s.code, error["kind"]) == (2, "validation")
        assert "PRISM_TEST_HOME is not set" in error["message"]
    else:
        assert s.code == 0, error
        notes = tmp_path / "home" / "prism-agent" / s.record["run_id"] / "notes"
        assert [p.name for p in notes.iterdir()] == ["r00000.log"]


# Each of 2 agents runs 3 steps of 10 lstats and 2 reads, 72 shared-path ops, and
# `atomic_replace` adds one check per shared file, 10 per group.
SHARED_CHECKS = [["atomic_replace", True, 82, 0], ["no_estale", True, 72, 0]]


@pytest.mark.parametrize(
    ("extra", "checks", "listed", "entries"),
    [
        pytest.param({"share": "dir"}, [], "shared/ws/d0000", 20, id="dir"),
        pytest.param(
            {"share": "tree"}, SHARED_CHECKS, "shared/ws/d0000", 10, id="tree"
        ),
        pytest.param(
            {"share": "file"}, SHARED_CHECKS, "shared/ws/d0000", 10, id="file"
        ),
        pytest.param(
            {"share": "tree", "share_group": 1},
            [["atomic_replace", True, 92, 0], ["no_estale", True, 72, 0]],
            "shared/g00001/ws/d0000",
            10,
            id="tree-group",
        ),
    ],
)
def test_share_levels(
    extra: dict[str, Any],
    checks: list[list[Any]],
    listed: str,
    entries: int,
    tmp_path: Path,
) -> None:
    s = run_session(tmp_path, {"agents_per_rank": 2, **extra})

    assert s.code == 0, s.record["error"]
    assert s.phases() == TWO_AGENTS
    assert s.checks() == checks
    assert len(os.listdir(s.run / listed)) == entries


TORN, MIXED = 0, -1


@pytest.mark.integration
def test_tree_torn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file missing in step 0 breaks `atomic_replace`, of the 10 shared files and
    the 3 steps of 10 lstats and 2 reads that the check judged, and leads the error,
    since the agent judged it in its phase before verify. The shared file that
    verify reads torn is wrong data, which the error names after it. It runs an
    agent.session job on one rank and took over 2 s in a floor-check run on CI, so
    it runs with the integration tests."""
    before_verify(monkeypatch, lambda run: flip_byte(run / "shared" / "ws"))
    fault_at(monkeypatch, "lstat", {11}, errno.ENOENT)

    s = run_session(tmp_path, {"share": "tree"})

    missing = f"{s.run}/shared/ws/d0000/f00000000"
    torn = f"{s.run}/shared/ws/d0000/f00000005"
    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": (
                "atomic_replace violated 1 of 46, first agent 0 step 0 lstat "
                f"{missing}: "
                "lstat raised ENOENT; rank 0 also failed, verify_mismatch: "
                f"{torn} matches no version of the tree or of its group's "
                "replayed edits (blake2b)"
            ),
            "rank": 0,
            "capability": None,
        },
        [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
    )


SHARED_VERIFY_FILE = "shared/ws/d0000/f00000000"


def change_shared_file(plant: str, run: Path) -> None:
    path = run / SHARED_VERIFY_FILE
    if plant == "leave":
        return
    if plant == "remove":
        path.unlink()
        return

    data = path.read_bytes()
    half = len(data) // 2
    changed = {
        "truncate": data[:half],
        "zero": data[:half] + bytes(len(data) - half),
        "extend": data + data[:half],
    }
    path.write_bytes(changed[plant])


@pytest.mark.parametrize(
    ("share", "fs_type", "durability", "edit_mode", "plant", "code", "error", "checks"),
    [
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "rename",
            "zero",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-zero",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "fsync",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-fsync-truncate",
        ),
        pytest.param(
            "file",
            "nfs4",
            "close",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="file-nfs4-close-truncate",
        ),
        pytest.param(
            "tree",
            "ext4",
            "close",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 0]],
            id="tree-ext4-close-truncate",
        ),
        pytest.param(
            "tree",
            "gpfs",
            "close",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-gpfs-close-truncate",
        ),
        pytest.param(
            "tree",
            "lustre",
            "close",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", True, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-lustre-close-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "rename",
            "remove",
            0,
            None,
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-remove",
        ),
        pytest.param(
            "tree",
            "ext4",
            "close",
            "rename",
            "remove",
            4,
            {
                "kind": "verify_mismatch",
                "message": "atomic_replace violated 1 of 46, first {path}",
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
            id="tree-ext4-close-remove",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "none",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-none-truncate",
        ),
        pytest.param(
            "tree",
            "ext4",
            "none",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 0]],
            id="tree-ext4-none-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "rename",
            "leave",
            0,
            None,
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-leave",
        ),
        pytest.param(
            "tree",
            "ext4",
            "close",
            "rename",
            "leave",
            0,
            None,
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 0]],
            id="tree-ext4-close-leave",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "none",
            "rename",
            "zero",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-none-zero",
        ),
        pytest.param(
            "file",
            "nfs4",
            "none",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="file-nfs4-none-truncate",
        ),
        pytest.param(
            "tree",
            "gpfs",
            "none",
            "rename",
            "truncate",
            0,
            None,
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            id="tree-gpfs-none-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "none",
            "rename",
            "remove",
            0,
            None,
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            id="tree-nfs4-none-remove",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "none",
            "rename",
            "leave",
            0,
            None,
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-none-leave",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-inplace-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "fsync",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-fsync-inplace-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "none",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-none-inplace-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "inplace",
            "extend",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 1500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-inplace-extend",
        ),
        pytest.param(
            "tree",
            "ext4",
            "close",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", True, 36, 0]],
            id="tree-ext4-close-inplace-truncate",
        ),
        pytest.param(
            "tree",
            "ext4",
            "fsync",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", True, 36, 0]],
            id="tree-ext4-fsync-inplace-truncate",
        ),
        pytest.param(
            "file",
            "nfs4",
            "close",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", False, 36, 0]],
            id="file-nfs4-close-inplace-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "inplace",
            "zero",
            0,
            None,
            [["inplace_atomic", False, 46, 1], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-inplace-zero",
        ),
        pytest.param(
            "tree",
            "gpfs",
            "close",
            "inplace",
            "truncate",
            0,
            None,
            [["inplace_atomic", False, 46, 1], ["no_estale", False, 36, 0]],
            id="tree-gpfs-close-inplace-truncate",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "inplace",
            "remove",
            0,
            None,
            [["inplace_atomic", False, 46, 1], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-inplace-remove",
        ),
        pytest.param(
            "tree",
            "nfs4",
            "close",
            "inplace",
            "leave",
            0,
            None,
            [["inplace_atomic", False, 46, 0], ["no_estale", False, 36, 0]],
            id="tree-nfs4-close-inplace-leave",
        ),
    ],
)
def test_a_shared_file_of_no_version_fails_verify_on_every_mount(
    share: str,
    fs_type: str,
    durability: str,
    edit_mode: str,
    plant: str,
    code: int,
    error: dict[str, object] | None,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every deferred close runs before the phase ends, so verify reads what the
    edits left. Under `rename` with `close` or `fsync` a present file of no version
    is wrong data on every mount. Where the mounts promise `close_to_open` it is
    wrong data under `rename` with `none` too, and so is an `inplace` file of
    another length, since each in-place edit truncates its file and writes its
    manifest size whole. A missing name stays a violation, and so does an `inplace`
    file of the manifest size whose bytes match no version. On mounts without
    `close_to_open`, such as gpfs, a present file of no version stays a violation
    under `inplace` and under `rename` with `none`."""
    runner_mounts(monkeypatch, lambda _: (fs_type, {}))
    before_verify(monkeypatch, functools.partial(change_shared_file, plant))

    s = run_session(
        tmp_path, {"share": share, "durability": durability, "edit_mode": edit_mode}
    )

    if error is not None:
        error = {
            **error,
            "message": str(error["message"]).format(path=s.run / SHARED_VERIFY_FILE),
        }
    assert (s.code, s.record["error"], s.checks()) == (code, error, checks)


@pytest.mark.parametrize(
    ("mount", "durability", "edit_mode", "plant", "code", "error", "checks"),
    [
        pytest.param(
            ("nfs4", {"nocto": ""}),
            "close",
            "inplace",
            "truncate",
            0,
            None,
            [["inplace_atomic", False, 46, 1], ["no_estale", False, 36, 0]],
            id="nfs4-nocto-close-inplace-truncate",
        ),
        pytest.param(
            ("nfs4", {"nocto": ""}),
            "none",
            "rename",
            "truncate",
            0,
            None,
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            id="nfs4-nocto-none-truncate",
        ),
        pytest.param(
            None,
            "close",
            "inplace",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": "{path} holds 500 bytes, not its manifest size of 1000",
                "rank": 0,
                "capability": None,
            },
            [["inplace_atomic", False, 46, 0], ["no_estale", True, 36, 0]],
            id="local-close-inplace-truncate",
        ),
        pytest.param(
            None,
            "none",
            "rename",
            "truncate",
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "{path} matches no version of the tree or of its group's "
                    "replayed edits (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 0]],
            id="local-none-truncate",
        ),
        pytest.param(
            None,
            "close",
            "inplace",
            "leave",
            0,
            None,
            [["inplace_atomic", False, 46, 0], ["no_estale", True, 36, 0]],
            id="local-close-inplace-leave",
        ),
    ],
)
def test_a_final_shared_file_is_judged_where_close_to_open_holds(
    mount: Mount | None,
    durability: str,
    edit_mode: str,
    plant: str,
    code: int,
    error: dict[str, object] | None,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The judgments for `rename` with `none` and for an `inplace` file of
    another length follow `close_to_open`. The real local mount promises it,
    and `nocto` removes it from an NFS mount."""
    if mount is not None:
        fs_type, options = mount
        runner_mounts(monkeypatch, lambda _: (fs_type, options))
    before_verify(monkeypatch, functools.partial(change_shared_file, plant))

    s = run_session(
        tmp_path, {"share": "tree", "durability": durability, "edit_mode": edit_mode}
    )

    if error is not None:
        error = {
            **error,
            "message": str(error["message"]).format(path=s.run / SHARED_VERIFY_FILE),
        }
    assert (s.code, s.record["error"], s.checks()) == (code, error, checks)


@pytest.mark.parametrize(
    ("fs_type", "durability", "fault", "code", "error", "checks"),
    [
        pytest.param(
            "nfs4",
            "close",
            TORN,
            4,
            {
                "kind": "verify_mismatch",
                "message": "agent 0 step 0 read {path}: 500 of 1000 bytes",
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="nfs4-close-torn",
        ),
        pytest.param(
            "nfs4",
            "close",
            MIXED,
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "agent 0 step 0 read {path}: 1000 bytes of no whole version "
                    "(blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="nfs4-close-mixed",
        ),
        pytest.param(
            "nfs4",
            "fsync",
            TORN,
            4,
            {
                "kind": "verify_mismatch",
                "message": "agent 0 step 0 read {path}: 500 of 1000 bytes",
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", False, 46, 0], ["no_estale", False, 36, 0]],
            id="nfs4-fsync-torn",
        ),
        pytest.param(
            "nfs4",
            "none",
            TORN,
            0,
            None,
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            id="nfs4-none-torn",
        ),
        pytest.param(
            "ext4",
            "close",
            TORN,
            4,
            {
                "kind": "verify_mismatch",
                "message": (
                    "atomic_replace violated 1 of 46, first agent 0 step 0 read "
                    "{path}: 500 of 1000 bytes"
                ),
                "rank": 0,
                "capability": None,
            },
            [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
            id="ext4-close-torn",
        ),
        pytest.param(
            "fuse.sshfs",
            "close",
            TORN,
            0,
            None,
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            id="fuse.sshfs-close-torn",
        ),
    ],
)
def test_a_steady_read_of_no_version_fails_on_nfs(
    fs_type: str,
    durability: str,
    fault: int,
    code: int,
    error: dict[str, object] | None,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With rename and close or fsync, a steady read of no whole version is wrong
    data on NFS. On ext4 the read violates atomic_replace. With durability none on
    NFS it counts as an unpromised atomic_replace violation, and so it does with
    close on fuse.sshfs, of mount class other.
    """
    runner_mounts(monkeypatch, lambda _: (fs_type, {}))
    fault_at(monkeypatch, "read_full", {11}, fault)

    s = run_session(
        tmp_path, {"share": "tree", "durability": durability, "edit_mode": "rename"}
    )

    if error is not None:
        path = s.run / "shared/ws/d0000/f00000004"
        error = {**error, "message": str(error["message"]).format(path=path)}
    assert (s.code, s.record["error"], s.checks()) == (code, error, checks)


class OsWith:
    """agent.py's `os`, with each `os.<name>` in `fns` replaced by its function."""

    def __init__(self, **fns: Callable[..., Any]) -> None:
        self.fns = fns

    def __getattr__(self, attr: str) -> Any:
        return self.fns.get(attr) or getattr(os, attr)


def fault_at(
    monkeypatch: pytest.MonkeyPatch, name: str, calls: Collection[int], code: int
) -> None:
    """Make each call numbered in `calls` of `name`, agent.py's `read_full` or an
    `os` function it calls, raise `OSError(code)`, counting per process. A `code` of
    `TORN` makes such a `read_full` return half the bytes it read, as a read of a
    file that a replace which is not atomic has torn does, and `MIXED` flips the
    first byte it read, as a read of the right length that mixes two versions
    does."""
    real = getattr(agent if name == "read_full" else os, name)
    made = 0

    def faulty(*args: Any) -> Any:
        nonlocal made
        made += 1
        if made in calls and code == TORN:
            return real(*args) // 2
        if made in calls and code == MIXED:
            got = real(*args)
            args[1][0] ^= 0xFF
            return got
        if made in calls:
            raise OSError(code, os.strerror(code))
        return real(*args)

    if name == "read_full":
        monkeypatch.setattr(agent, "read_full", faulty)
    else:
        monkeypatch.setattr(agent, "os", OsWith(**{name: faulty}))


def eio_once(helper: str, end: str) -> Callable[[pytest.MonkeyPatch], None]:
    """Return an arm that makes the first read by the `agent` module's `helper` of
    a path ending in `end` give the `Fault` of a read that met EIO."""

    def arm(monkeypatch: pytest.MonkeyPatch) -> None:
        fail_on_call(monkeypatch, agent, helper, 1, "fault", lambda p: p.endswith(end))

    return arm


def close_eio_at(helper: str, end: str) -> Callable[[pytest.MonkeyPatch], None]:
    """Return an arm that makes the close after each read by the `agent` module's
    `helper` of a path ending in `end` fail with EIO."""

    def arm(monkeypatch: pytest.MonkeyPatch) -> None:
        real = getattr(agent, helper)

        def read(path: str) -> tuple[Any, Fault | None]:
            got, shut = real(path)
            return (got, Fault("close", "EIO", path) if path.endswith(end) else shut)

        monkeypatch.setattr(agent, helper, read)

    return arm


@pytest.mark.parametrize(
    ("extra", "arm", "arm_phase", "kind", "message", "checks"),
    [
        pytest.param(
            {"share": "tree"},
            lambda mp: fault_at(mp, "lstat", {11}, errno.EIO),
            None,
            "io_error",
            "steady faults: lstat EIO 1, first agent 0 step 0: lstat of "
            "{run}/shared/ws/d0000/f00000000 raised EIO; 35 of 36 lstats and reads "
            "checked",
            [["atomic_replace", True, 45, 0], ["no_estale", True, 35, 0]],
            id="steady",
        ),
        pytest.param(
            {"cleanup": True, "walk": "readdir"},
            eio_once("_digest", "/rank0/ws/d0000/f00000000"),
            "steady",
            "io_error",
            "steady faults: read EIO 1, first steady: read of "
            "{run}/rank0/ws/d0000/f00000000 raised EIO; 1 of 1 agent phases, 9 of 10 "
            "files checked",
            [],
            id="episode",
        ),
        pytest.param(
            {"cleanup": True, "walk": "readdir"},
            close_eio_at("_digest", "/rank0/ws/d0000/f00000000"),
            "steady",
            "io_error",
            "steady faults: close EIO 1, first steady: close of "
            "{run}/rank0/ws/d0000/f00000000 raised EIO; 1 of 1 agent phases, 10 of 10 "
            "files checked",
            [],
            id="episode-close",
        ),
        pytest.param(
            {"cleanup": True},
            eio_once("read_whole_and_close", "/notes/r00000.log"),
            None,
            "scenario_error",
            "verify faults: read EIO 1, first verify: read of "
            "{run}/notes/r00000.log raised EIO; 10 of 11 files, 1 of 1 workspaces "
            "checked",
            [],
            id="workspace",
        ),
        pytest.param(
            {**GIT, "commit": True},
            eio_once("read_whole_and_close", "/notes/r00000.log"),
            None,
            "scenario_error",
            "verify faults: read EIO 1, first verify: read of "
            "{run}/notes/r00000.log raised EIO; 23 of 24 files, 1 of 1 branches "
            "checked",
            [],
            id="branch",
            marks=[needs_git, pytest.mark.integration],
        ),
    ],
)
def test_fault_words_count_what_each_check_judges(
    extra: dict[str, Any],
    arm: Callable[[pytest.MonkeyPatch], None],
    arm_phase: str | None,
    kind: str,
    message: str,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A storage fault's words count the events of every check of its stage, with
    one count for each unit the checks judge in. Under `share=tree` the steady
    steps' events are their 36 lstats and reads of the shared tree, which the
    phase's checks of `atomic_replace` and `no_estale` judge together, so each
    counts once, and the lstat that met EIO is the one left unread. After the
    steady phase of `walk=readdir` with cleanup, the agent's listings of the
    phase are 1 agent phase and its workspace 10 files. The workspace check runs
    in the work that the phase defers, so its fault, a failed read or a failed
    close after a read, names `steady` as its reader, not `verify`. In verify,
    beside the notes file and the 10 files of the source, the workspace that
    cleanup removed is 1 workspace, and with `commit` the 13 objects git wrote
    and the 10 workspace files are files, and the agent's branch is 1 branch. Its
    `branch` case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    if arm_phase is None:
        arm(monkeypatch)
    else:
        before_phase(monkeypatch, arm_phase, lambda _: arm(monkeypatch))

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": kind,
            "message": message.format(run=s.run),
            "rank": 0,
            "capability": None,
        },
        checks,
    )


# An agent starts with 10 lstats and 10 reads, so call 11 is the first of steady.
# Steady is 3 steps of 10 lstats, 2 reads of 1000 bytes, 2 edits of 1000 bytes, and
# a 256-byte note, and step 0 reads f00000004 then f00000007 (seed 0). `checked`
# is those 36 lstats and reads per agent, plus 10 shared files for atomic_replace
# or, under edit_mode=inplace, inplace_atomic.
# A step that met a storage error goes on, but fails its op, so it adds one to
# `errno_counts` and nothing to steady's ops or bytes, and still counts in the raw
# `agent_ops`.
@pytest.mark.parametrize(
    ("extra", "fault", "fs_type", "code", "steady", "checks", "lost", "error"),
    [
        pytest.param(
            {"share": "tree"},
            ("read_full", {11, 12}, errno.ESTALE),
            "ext4",
            4,
            ("steady", 2, 8512),
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 2]],
            0,
            [
                "verify_mismatch",
                (
                    "no_estale violated 2 of 36, first agent 0 step 0 read "
                    "{run}/shared/ws/d0000/f00000004: read raised ESTALE"
                ),
            ],
            id="estale-read",
        ),
        pytest.param(
            {"share": "tree", "search": "scan"},
            ("read_full", {11}, errno.ESTALE),
            "ext4",
            4,
            ("steady", 2, 24512),
            [["atomic_replace", True, 70, 0], ["no_estale", True, 60, 1]],
            0,
            [
                "verify_mismatch",
                (
                    "no_estale violated 1 of 60, first agent 0 step 0 read "
                    "{run}/shared/ws/d0000/f00000000: read raised ESTALE"
                ),
            ],
            id="estale-scan",
        ),
        pytest.param(
            {"share": "tree"},
            ("read_full", {11, 12}, TORN),
            "ext4",
            4,
            ("steady", 3, 11768),
            [["atomic_replace", True, 46, 2], ["no_estale", True, 36, 0]],
            0,
            [
                "verify_mismatch",
                (
                    "atomic_replace violated 2 of 46, first agent 0 step 0 read "
                    "{run}/shared/ws/d0000/f00000004: 500 of 1000 bytes"
                ),
            ],
            id="torn-read",
        ),
        pytest.param(
            {"share": "file", "search": "scan"},
            ("read_full", {11}, TORN),
            "ext4",
            4,
            ("steady", 3, 36268),
            [["atomic_replace", True, 70, 1], ["no_estale", True, 60, 0]],
            0,
            [
                "verify_mismatch",
                (
                    "atomic_replace violated 1 of 70, first agent 0 step 0 read "
                    "{run}/shared/ws/d0000/f00000000: 500 of 1000 bytes"
                ),
            ],
            id="torn-scan",
        ),
        pytest.param(
            {"share": "tree"},
            ("read_full", {11}, MIXED),
            "ext4",
            4,
            ("steady", 3, 12768),
            [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
            0,
            [
                "verify_mismatch",
                (
                    "atomic_replace violated 1 of 46, first agent 0 step 0 read "
                    "{run}/shared/ws/d0000/f00000004: 1000 bytes of no whole "
                    "version (blake2b)"
                ),
            ],
            id="mixed-read",
        ),
        pytest.param(
            {"share": "file", "search": "scan"},
            ("read_full", {11}, MIXED),
            "ext4",
            4,
            ("steady", 3, 36768),
            [["atomic_replace", True, 70, 1], ["no_estale", True, 60, 0]],
            0,
            [
                "verify_mismatch",
                (
                    "atomic_replace violated 1 of 70, first agent 0 step 0 read "
                    "{run}/shared/ws/d0000/f00000000: 1000 bytes of no whole "
                    "version (blake2b)"
                ),
            ],
            id="mixed-scan",
        ),
        pytest.param(
            {"share": "tree"},
            ("lstat", {11}, errno.ENOENT),
            "ext4",
            4,
            ("steady", 2, 8512),
            [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
            0,
            [
                "verify_mismatch",
                (
                    "atomic_replace violated 1 of 46, first agent 0 step 0 lstat "
                    "{run}/shared/ws/d0000/f00000000: lstat raised ENOENT"
                ),
            ],
            id="enoent-lstat-ext4",
        ),
        pytest.param(
            {"share": "file"},
            ("lstat", {11}, errno.ENOENT),
            "nfs",
            0,
            ("steady", 2, 8512),
            [["atomic_replace", False, 46, 1], ["no_estale", False, 36, 0]],
            0,
            None,
            id="enoent-lstat-nfs",
        ),
        pytest.param(
            {"share": "tree", "edit_mode": "inplace"},
            ("lstat", {11}, errno.ENOENT),
            "ext4",
            0,
            ("steady", 2, 8512),
            [["inplace_atomic", False, 46, 1], ["no_estale", True, 36, 0]],
            0,
            None,
            id="enoent-lstat-inplace",
        ),
        pytest.param(
            {"share": "tree", "agents_per_rank": 2},
            ("replace", {1}, errno.ETXTBSY),
            "ext4",
            0,
            ("steady", 4, 17024),
            [["atomic_replace", True, 82, 0], ["no_estale", True, 72, 0]],
            # Each agent process counts its own calls, so each loses one edit.
            2,
            None,
            id="etxtbsy-replace-2-agents",
        ),
        pytest.param(
            {},
            ("read_full", {11}, errno.ESTALE),
            "ext4",
            4,
            None,
            [],
            None,
            [
                "scenario_error",
                "agent 0 step 0 read {run}/rank0/ws/d0000/f00000004: read raised ESTALE",
            ],
            id="private-raises",
        ),
        pytest.param(
            {},
            ("lstat", {11}, errno.EIO),
            "ext4",
            4,
            None,
            [],
            None,
            [
                "scenario_error",
                "agent 0 step 0 lstat {run}/rank0/ws/d0000/f00000000: lstat raised EIO",
            ],
            id="private-lstat-raises",
        ),
        pytest.param(
            {"share": "dir"},
            ("read_full", {11}, errno.ESTALE),
            "ext4",
            4,
            None,
            [],
            None,
            [
                "scenario_error",
                (
                    "agent 0 step 0 read {run}/shared/ws/d0000/a00000-f00000004: read "
                    "raised ESTALE"
                ),
            ],
            id="dir-raises",
        ),
        pytest.param(
            {"share": "tree"},
            ("read_full", {11}, errno.EIO),
            "ext4",
            4,
            ("steady", 2, 8512),
            [["atomic_replace", True, 45, 0], ["no_estale", True, 35, 0]],
            0,
            [
                "io_error",
                (
                    "steady faults: read EIO 1, first agent 0 step 0: read of "
                    "{run}/shared/ws/d0000/f00000004 raised EIO; 35 of 36 lstats "
                    "and reads checked"
                ),
            ],
            id="eio-counted",
        ),
        pytest.param(
            {"share": "tree"},
            ("read_full", {11, 12}, errno.EIO),
            "ext4",
            4,
            ("steady", 2, 8512),
            [["atomic_replace", True, 44, 0], ["no_estale", True, 34, 0]],
            0,
            [
                "io_error",
                (
                    "steady faults: read EIO 2, first agent 0 step 0: read of "
                    "{run}/shared/ws/d0000/f00000004 raised EIO; 34 of 36 lstats "
                    "and reads checked"
                ),
            ],
            id="eio-counted-twice",
        ),
    ],
)
def test_shared_faults(
    extra: dict[str, Any],
    fault: tuple[str, set[int], int],
    fs_type: str,
    code: int,
    steady: tuple[str, int, int] | None,
    checks: list[list[Any]],
    lost: int | None,
    error: list[str] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner_mounts(monkeypatch, lambda _: (fs_type, {}))
    fault_at(monkeypatch, *fault)

    s = run_session(tmp_path, extra)

    assert s.code == code
    agents = extra.get("agents_per_rank", 1)
    assert s.phases() == [
        ("startup", agents, agents * 10000),
        *([steady] if steady else []),
    ]
    assert s.checks() == checks
    if error is None:
        assert s.record["error"] is None
    else:
        assert s.record["error"]["kind"] == error[0]
        assert error[1].format(run=s.run) in s.record["error"]["message"]
    if steady:
        assert s.raw("steady")["lost_edits"] == lost
        failed = 3 * agents - steady[1]
        errnos = next(p for p in s.record["phases"] if p["name"] == "steady")
        assert sum(errnos["errno_counts"].values()) == failed
        assert sum(s.raw("steady")["agent_ops"]) == 3 * agents


def agent_phase(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Return a list of the name of the phase whose share the agent of this process
    last began to run and the agent's index k, kept by `_run_agent` in each
    process."""
    run = AgentSession._run_agent
    current: list[Any] = ["", 0]

    def tracked(self: AgentSession, phase: PhaseSpec, *args: Any) -> Any:
        current[:] = [phase.name, args[-1]]
        return run(self, phase, *args)

    monkeypatch.setattr(AgentSession, "_run_agent", tracked)
    return current


def leave_out_once(
    monkeypatch: pytest.MonkeyPatch, current: list[Any], phases: Collection[str]
) -> None:
    """Make the first steady listing in each of `phases` of each agent process that
    returns `f00000003` leave it out, where `current` holds the phase by
    `agent_phase`."""
    done: set[str] = set()

    def serve(path: str, names: list[str]) -> list[str]:
        phase = current[0]
        if phase in phases and phase not in done and "f00000003" in names:
            done.add(phase)
            return [name for name in names if name != "f00000003"]
        return names

    listings(monkeypatch, serve)


def fail_replaces(
    monkeypatch: pytest.MonkeyPatch,
    current: list[Any],
    phase: str,
    codes: Mapping[int, Sequence[int]],
) -> None:
    """Make the first `os.replace` calls of agent.py in `phase` of agent k raise the
    errnos of `codes[k]` in turn, where `current` holds the phase and k by
    `agent_phase`. Under `share=tree` an ETXTBSY is a lost edit."""
    real = os.replace
    made = 0

    def replace(*args: Any) -> None:
        nonlocal made
        mine = codes.get(current[1], ())
        if current[0] == phase and made < len(mine):
            made += 1
            code = mine[made - 1]
            raise OSError(code, os.strerror(code))
        real(*args)

    monkeypatch.setattr(agent, "os", OsWith(replace=replace))


EIO_WORDS = "[Errno 5] Input/output error"


@pytest.mark.parametrize("agents", [1, 2])
def test_steady_keeps_its_counts_through_a_later_raise(
    agents: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steady phase under `share=tree` and `walk=readdir` that raises after its
    agents counted lost edits and a file that a listing left out keeps a raw file
    of only `lost_edits` and `walk_unlisted`, in the rank's process and with
    forked agents. Each agent lists the directory of `f00000003` without it, and
    agent 0 loses one edit and agent 1 two to ETXTBSY before each raises EIO."""
    current = agent_phase(monkeypatch)
    leave_out_once(monkeypatch, current, ["steady"])
    busy, eio = errno.ETXTBSY, errno.EIO
    fail_replaces(
        monkeypatch, current, "steady", {0: [busy, eio], 1: [busy] * 2 + [eio]}
    )

    s = run_session(
        tmp_path, {"share": "tree", "walk": "readdir", "agents_per_rank": agents}
    )

    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    assert s.record["error"]["message"] == (
        EIO_WORDS
        if agents == 1
        else f"agent 0: {EIO_WORDS}; also failed, scenario_error: agent 1: {EIO_WORDS}"
    )
    assert s.phases() == [("startup", agents, agents * 10000)]
    assert s.raw("steady") == {
        "lost_edits": {1: 1, 2: 3}[agents],
        "walk_unlisted": agents,
    }


@pytest.mark.parametrize("agents", [1, 2])
@pytest.mark.parametrize("raises", [False, True], ids=["passes", "raises"])
def test_steady_counts_only_its_own_episode(
    agents: int, raises: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each steady raw file counts only the files that its own episode's listings
    left out, in the rank's process and with forked agents. Each agent's first
    listing that returns `f00000003` leaves it out in steady-0, and steady-1
    meets nothing, so steady-1's file counts none. With `raises` each agent's
    first listing that returns it in steady-1 leaves it out too, and its first
    edit then raises EIO, so the file that steady-1 keeps counts one per agent.
    Under `share=private` a left-out file is wrong data, so the run fails with
    `verify_mismatch` either way."""
    current = agent_phase(monkeypatch)
    phases = ["steady-0", *(["steady-1"] if raises else [])]
    leave_out_once(monkeypatch, current, phases)
    if raises:
        eio = [errno.EIO]
        fail_replaces(monkeypatch, current, "steady-1", {0: eio, 1: eio})

    s = run_session(
        tmp_path,
        {"walk": "readdir", "agents_per_rank": agents, "cleanup": True, "episodes": 2},
    )

    assert (s.code, s.record["error"]["kind"]) == (4, "verify_mismatch")
    assert s.raw("steady-0")["walk_unlisted"] == agents
    if raises:
        assert EIO_WORDS in s.record["error"]["message"]
        assert s.raw("steady-1") == {"walk_unlisted": agents}
    else:
        assert EIO_WORDS not in s.record["error"]["message"]
        assert s.raw("steady-1")["walk_unlisted"] == 0


@pytest.mark.parametrize(
    ("name", "calls", "code", "rows", "met"),
    [
        pytest.param(
            "read_full",
            {11, 12},
            TORN,
            [["atomic_replace", True, 36, 2], ["no_estale", True, 36, 0]],
            "read {run}/shared/ws/d0000/f00000004: 500 of 1000 bytes",
            id="torn",
        ),
        pytest.param(
            "lstat",
            {11},
            errno.ENOENT,
            [["atomic_replace", True, 36, 1], ["no_estale", True, 36, 0]],
            "lstat {run}/shared/ws/d0000/f00000000: lstat raised ENOENT",
            id="enoent",
        ),
        pytest.param(
            "lstat",
            {11},
            errno.ESTALE,
            [["atomic_replace", True, 36, 0], ["no_estale", True, 36, 1]],
            "lstat {run}/shared/ws/d0000/f00000000: lstat raised ESTALE",
            id="estale",
        ),
    ],
)
def test_shared_reads_survive_a_failed_steady_phase(
    name: str,
    calls: set[int],
    code: int,
    rows: list[list[Any]],
    met: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torn reads, an ENOENT, or an ESTALE of the shared tree in steady, which the
    agent judges between steps, and a steady phase that then fails, so no verify
    runs: the run still fails with `verify_mismatch`, the phase's error after it,
    and the record keeps both checks of the 36 shared reads the agent judged,
    promised as the local mount promises them, as verify would judge them."""
    fault_at(monkeypatch, name, calls, code)
    fail_after_phase(monkeypatch, AgentSession, "steady")

    s = run_session(tmp_path, {"share": "tree"})

    first = f"agent 0 step 0 {met.format(run=s.run)}"
    prop, _, judged, n = next(row for row in rows if row[3])
    example = next(c for c in s.record["semantics"] if c["property"] == prop)
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "verify_mismatch",
        f"{prop} violated {n} of {judged}, first {first}{AFTER_PHASE}",
    )
    assert (s.checks(), example["example"]) == (rows, first)


def in_steady(
    monkeypatch: pytest.MonkeyPatch, plant: Callable[[pytest.MonkeyPatch], None]
) -> None:
    """Make the patches of `plant` hold only while an agent runs a steady phase."""
    steady = AgentSession._steady

    def planted(self: AgentSession, *args: Any) -> Any:
        with monkeypatch.context() as m:
            plant(m)
            return steady(self, *args)

    monkeypatch.setattr(AgentSession, "_steady", planted)


def raise_stale(*args: Any) -> NoReturn:
    raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))


def close_stale(fd: int) -> NoReturn:
    """Close `fd`, then raise ESTALE, as a close that frees its fd and reports a
    stale file handle does."""
    os.close(fd)
    raise_stale()


PEER_TEMP = "f00000003.tmp.7"


def plant_peer_temp(run: Path) -> None:
    """Write `PEER_TEMP`, the temp file of an edit of agent 7, which no manifest
    names, into the shared tree of `run`, so a scan reads it as a peer's temp
    file."""
    (run / "shared" / "ws" / "d0000" / PEER_TEMP).write_bytes(b"t" * 100)


@pytest.mark.parametrize(
    ("temp", "tries"),
    [pytest.param(False, 20, id="tree-reads"), pytest.param(True, 21, id="temp-read")],
)
def test_stale_tree_counts_one_no_estale_event_per_try(
    temp: bool, tries: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In steady every lstat and read of the shared tree under `search=scan`, and
    every close, raises ESTALE. Each lstat, and each read with its close, is one
    event of `no_estale` with one violation, so step 0's 10 lstats and 10 reads
    are 20 violations of 20, and the close of the agent's own temp file, which
    fails the step, follows them. With `temp`, the scan also reads a peer's temp
    file, one more try and violation, 21 of 21."""
    if temp:
        after_setup(monkeypatch, plant_peer_temp)

    def plant(m: pytest.MonkeyPatch) -> None:
        m.setattr(agent, "os", OsWith(lstat=raise_stale))
        m.setattr(agent, "read_full", raise_stale)
        m.setattr(faults_module, "os", OsWith(close=close_stale))

    in_steady(monkeypatch, plant)

    s = run_session(tmp_path, {"share": "tree", "search": "scan"})

    tree = f"{s.run}/shared/ws/d0000"
    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": (
                f"no_estale violated {tries} of {tries}, first agent 0 step 0 lstat "
                f"{tree}/f00000000: lstat raised ESTALE; rank 0 also failed, "
                f"io_error: close of {tree}/f00000005.tmp.0 raised ESTALE"
            ),
            "rank": 0,
            "capability": None,
        },
        [["atomic_replace", True, 20, 0], ["no_estale", True, tries, tries]],
    )


def fail_first(m: pytest.MonkeyPatch, name: str, read: int | None, close: int) -> None:
    """Make the first read of the file `name` raise `read`, or read the file when
    `read` is None, and the close after it raise `close` once it closed the fd, as
    `close_stale` does."""
    met: set[str] = set()

    def named(fd: int) -> bool:
        return os.readlink(f"/proc/self/fd/{fd}").endswith(f"/{name}")

    def failing_read(fd: int, view: memoryview) -> int:
        if read is not None and "read" not in met and named(fd):
            met.add("read")
            raise OSError(read, os.strerror(read))
        return posix.read_full(fd, view)

    def failing_close(fd: int) -> None:
        hit = "close" not in met and named(fd)
        os.close(fd)
        if hit:
            met.add("close")
            raise OSError(close, os.strerror(close))

    m.setattr(agent, "read_full", failing_read)
    m.setattr(faults_module, "os", OsWith(close=failing_close))


@pytest.mark.parametrize(
    ("search", "name", "judged", "checks"),
    [
        pytest.param(
            "pick",
            "f00000004",
            "35 of 36 lstats and reads",
            [["atomic_replace", True, 45, 0], ["no_estale", True, 35, 0]],
            id="tree-read",
        ),
        pytest.param(
            "scan",
            PEER_TEMP,
            "60 of 60 lstats and reads, 2 of 2 temp file reads",
            [["atomic_replace", True, 70, 0], ["no_estale", True, 62, 0]],
            id="temp-read",
        ),
    ],
)
def test_close_estale_after_an_unjudged_read_is_a_fault(
    search: str,
    name: str,
    judged: str,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steady's first read of a file of the shared tree meets EIO, and its close
    ESTALE. The EIO leaves the read unjudged, so the close's ESTALE is a storage
    fault of the phase beside it and no event of `no_estale`, and the run fails
    with both faults. A tree file's read leaves 35 of the 36 lstats and reads
    judged. Under `search=scan` the read is of a peer's temp file, so all 60
    tree lstats and reads are judged. The words count each lstat and read once,
    which both checks judge, and the 2 temp file reads that only `no_estale`
    judged in a unit of their own, while the failed temp file read is a fault
    of the phase and no read."""
    if name == PEER_TEMP:
        after_setup(monkeypatch, plant_peer_temp)
    in_steady(monkeypatch, lambda m: fail_first(m, name, errno.EIO, errno.ESTALE))

    s = run_session(tmp_path, {"share": "tree", "search": search})

    read = f"{s.run}/shared/ws/d0000/{name}"
    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": "io_error",
            "message": (
                "steady faults: close ESTALE 1, read EIO 1, first agent 0 step 0: "
                f"read of {read} raised EIO; {judged} checked"
            ),
            "rank": 0,
            "capability": None,
        },
        checks,
    )


@pytest.mark.parametrize(
    ("close", "kind", "words", "violations"),
    [
        pytest.param(
            errno.ESTALE,
            "verify_mismatch",
            "no_estale violated 1 of 63, first agent 0 step 0 read {read}: close "
            "raised ESTALE",
            1,
            id="estale",
        ),
        pytest.param(
            errno.EIO,
            "io_error",
            "steady faults: close EIO 1, first agent 0 step 0: close of {read} raised "
            "EIO; 60 of 60 lstats and reads, 3 of 3 temp file reads checked",
            0,
            id="eio",
        ),
    ],
)
def test_close_fault_after_a_whole_temp_read(
    close: int,
    kind: str,
    words: str,
    violations: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steady's scan reads a peer's temp file whole, and the close after it fails.
    The read was judged and raised nothing, so the close's ESTALE is the try's one
    violation of `no_estale`, and any other errno a storage fault of the phase
    beside the reads judged: the 60 lstats and reads of tree files, which both
    checks judge once each, and the 3 temp file reads that only `no_estale`
    judges. Dropping the close's fault after a whole read would lose the
    violation or the fault."""
    after_setup(monkeypatch, plant_peer_temp)
    in_steady(monkeypatch, lambda m: fail_first(m, PEER_TEMP, None, close))

    s = run_session(tmp_path, {"share": "tree", "search": "scan"})

    read = f"{s.run}/shared/ws/d0000/{PEER_TEMP}"
    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": kind,
            "message": words.format(read=read),
            "rank": 0,
            "capability": None,
        },
        [["atomic_replace", True, 70, 0], ["no_estale", True, 63, violations]],
    )


def eio_notes_open(path: str, flags: int, *args: Any) -> int:
    """Open `path` as `os.open` does, except that an append open, the open of an
    agent's notes file, raises EIO."""
    if flags & os.O_APPEND:
        raise OSError(errno.EIO, os.strerror(errno.EIO))
    return os.open(path, flags, *args)


def raise_in_step_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make an agent's step 1 raise `IoError` before it starts."""
    real = agent._step

    def step(params: AgentSessionParams, env: Any, s: int, *rest: Any) -> int:
        if s == 1:
            raise IoError("planted in step 1")
        return real(params, env, s, *rest)

    monkeypatch.setattr(agent, "_step", step)


def raise_at_notes_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the open of an agent's notes file in steady raise EIO."""
    in_steady(
        monkeypatch, lambda m: m.setattr(agent, "os", OsWith(open=eio_notes_open))
    )


EIO_WORDS = "[Errno 5] Input/output error"


@pytest.mark.parametrize(
    ("raises", "agents", "judged", "after"),
    [
        pytest.param(
            raise_at_notes_open,
            1,
            12,
            f"scenario_error: {EIO_WORDS}",
            id="same-step-1-agent",
        ),
        pytest.param(
            raise_at_notes_open,
            2,
            24,
            f"scenario_error: agent 0: {EIO_WORDS}; also failed, scenario_error: "
            f"agent 1: {EIO_WORDS}",
            id="same-step-2-agents",
        ),
        pytest.param(
            raise_in_step_1,
            1,
            12,
            "io_error: planted in step 1",
            id="next-step-1-agent",
        ),
        pytest.param(
            raise_in_step_1,
            2,
            24,
            "io_error: agent 0: planted in step 1; also failed, io_error: agent 1: "
            "planted in step 1",
            id="next-step-2-agents",
        ),
    ],
)
def test_a_step_that_raises_keeps_the_shared_reads_it_judged(
    raises: Callable[[pytest.MonkeyPatch], None],
    agents: int,
    judged: int,
    after: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each agent's step 0 reads the shared f00000004 torn, then a step raises:
    step 0 itself at the open of its notes file, after its reads but before the
    agent judged them, or step 1 as it starts. The run fails with
    `verify_mismatch` naming the torn read of each agent's 10 lstats and 2 reads,
    the step's error after it."""
    fault_at(monkeypatch, "read_full", {11}, TORN)
    raises(monkeypatch)

    s = run_session(tmp_path, {"share": "tree", "agents_per_rank": agents})

    torn = f"{s.run}/shared/ws/d0000/f00000004"
    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": (
                f"atomic_replace violated {agents} of {judged}, first agent 0 step 0 "
                f"read {torn}: 500 of 1000 bytes; rank 0 also failed, {after}"
            ),
            "rank": 0,
            "capability": None,
        },
        [["atomic_replace", True, judged, agents], ["no_estale", True, judged, 0]],
    )


def test_failed_steady_phase_on_nfs_keeps_atomic_replace_unpromised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On NFS agents read the shared files that others rename over, which the
    client may hold open, so the steady check of `atomic_replace` takes the
    promise of a file held open through a rename, which NFS does not make. A
    steady lookup's ENOENT is then no promised violation, and once the steady
    phase fails, so no verify judges the tree, the phase's error leads. A steady
    check that took the plain NFS promise would fail the run as
    `verify_mismatch`."""
    runner_mounts(monkeypatch, lambda _: ("nfs", {}))
    fault_at(monkeypatch, "lstat", {11}, errno.ENOENT)
    fail_after_phase(monkeypatch, AgentSession, "steady")

    s = run_session(tmp_path, {"share": "tree"})

    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": "io_error",
            "message": "EIO planted after the phase",
            "rank": 0,
            "capability": None,
        },
        [["atomic_replace", False, 36, 1], ["no_estale", False, 36, 0]],
    )


def test_walk_left_out_file_survives_a_failed_steady_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `private` a whole listing leaves out f00000003, wrong data that the
    agent judges in its step, and the steady phase then fails, so no verify runs.
    The run still fails with `verify_mismatch` naming the listing, the phase's
    error after it."""
    left = [False]

    def leave_out(path: str, names: list[str]) -> list[str]:
        if left[0]:
            return names
        left[0] = True
        return [n for n in names if n != "f00000003"]

    listings(monkeypatch, leave_out)
    fail_after_phase(monkeypatch, AgentSession, "steady")

    s = run_session(tmp_path, {"walk": "readdir"})

    d = f"{s.run}/rank0/ws/d0000"
    message = (
        "walk=readdir listings of private workspaces left out files, first agent 0 "
        f"step 0 listdir {d} left out f00000003{AFTER_PHASE}"
    )
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "verify_mismatch",
        message,
    )


def test_temp_files_count_only_for_no_estale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scan also reads a peer's temp file in the shared tree, which holds no
    version to compare, so it counts in `no_estale` and not in `atomic_replace`."""
    after_setup(monkeypatch, plant_peer_temp)

    s = run_session(tmp_path, {"share": "tree", "search": "scan"})

    assert s.code == 0, s.record["error"]
    # 3 steps scan the 10000-byte tree and the 100-byte temp file, edit 2000 bytes,
    # and note 256. Each step's 10 lstats and 10 tree reads count for both checks,
    # the 10 shared files for atomic_replace, and the 3 temp reads for no_estale.
    assert s.phases() == [("startup", 1, 10000), ("steady", 3, 37068)]
    assert s.checks() == [["atomic_replace", True, 70, 0], ["no_estale", True, 63, 0]]


# Seed 0 plans the edits of f00000005 and f00000009, f00000005 and f00000002, and
# f00000009 and f00000005 in the 3 steps.
EDITED = ["f00000005", "f00000009", "f00000005", "f00000002", "f00000009", "f00000005"]


@pytest.mark.parametrize(
    ("extra", "root", "suffix", "replaces"),
    [
        pytest.param({}, "target", ".tmp.0", 6, id="rename"),
        pytest.param({"edit_mode": "inplace"}, "target", "", 0, id="inplace"),
        pytest.param(
            {"edit_mode": "inplace", "scratch_target": "{scratch}"},
            "scratch",
            "",
            0,
            id="inplace-scratch",
        ),
        pytest.param(
            {
                "edit_mode": "inplace",
                "start_method": "hardlink",
                "scratch_target": "{scratch}",
            },
            "scratch",
            "",
            0,
            id="inplace-hardlink-scratch",
        ),
    ],
)
def test_edit_calls(
    extra: dict[str, Any],
    root: str,
    suffix: str,
    replaces: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each steady edit under `rename` writes `<path>.tmp.0` and renames it over
    the file. Under `inplace` it opens the file itself with `O_TRUNC` and renames
    nothing, also under `scratch_target`, where the first edit of a file creates
    it, and the edits pass verify, which under `hardlink` also checks that no edit
    wrote through a link into the source tree."""
    opens: list[tuple[str, int]] = []
    renamed = [0]
    steady, real_open, real_replace = AgentSession._steady, os.open, os.replace

    def traced_steady(self: AgentSession, *args: Any) -> Any:
        monkeypatch.setattr(os, "open", traced_open)
        monkeypatch.setattr(os, "replace", traced_replace)
        try:
            return steady(self, *args)
        finally:
            monkeypatch.setattr(os, "open", real_open)
            monkeypatch.setattr(os, "replace", real_replace)

    def traced_open(path: str, flags: int, *args: Any) -> int:
        if flags & os.O_WRONLY and not flags & os.O_APPEND:
            where = str(Path(path).relative_to(tmp_path))
            opens.append((re.sub(r"prism-agent/[^/]+/", "", where), flags))
        return real_open(path, flags, *args)

    def traced_replace(*args: Any) -> None:
        renamed[0] += 1
        real_replace(*args)

    monkeypatch.setattr(AgentSession, "_steady", traced_steady)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    params = {k: v.format(scratch=scratch) for k, v in extra.items()}

    s = run_session(tmp_path, params)

    assert s.code == 0, s.record["error"]
    write = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC
    assert (opens, renamed[0]) == (
        [(f"{root}/rank0/ws/d0000/{f}{suffix}", write) for f in EDITED],
        replaces,
    )


# Seed 0 plans payload 12 for f00000005 in agent 0's step 0, and payload 14 for
# f00000004 only in agent 1's step 2 of two agents. Agent 0's step 0 reads f00000004
# first, and no agent of one plans an edit of it. With `share_group` 1 the two agents
# share no tree, so agent 1's plan is no version of agent 0's file.
@pytest.mark.parametrize(
    ("config", "payload", "group", "code", "checks"),
    [
        pytest.param(
            {"agents_per_rank": 1},
            12,
            "",
            4,
            [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
            id="other-path",
        ),
        pytest.param(
            {"agents_per_rank": 2},
            14,
            "",
            0,
            [["atomic_replace", True, 82, 0], ["no_estale", True, 72, 0]],
            id="peer-edit",
        ),
        pytest.param(
            {"agents_per_rank": 2, "share_group": 1},
            14,
            "g00000/",
            4,
            [["atomic_replace", True, 92, 1], ["no_estale", True, 72, 0]],
            id="other-group",
        ),
    ],
)
def test_shared_read_versions_are_per_path(
    config: dict[str, Any],
    payload: int,
    group: str,
    code: int,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A steady read of a shared file holds a whole version only when it is the
    file's manifest version or a payload an agent of the group plans to write to
    that file. Another file's or another group's whole edit payload of the same size
    breaks `atomic_replace`."""
    real = agent._read_checked_and_close
    shared = f"/shared/{group}ws/d0000/f00000004"
    served: list[str] = []

    def serve_payload(
        path: str, buf: AlignedBuffer, keep: memoryview | None = None
    ) -> tuple[int | Fault, Fault | None]:
        # Only a steady read of the shared tree passes a `keep`.
        if keep is None or served or not path.endswith(shared):
            return real(path, buf, keep)
        served.append(path)
        keep[:1000] = agent._payload(0, payload * 1000, 1000, "binary")
        return 1000, None

    monkeypatch.setattr(agent, "_read_checked_and_close", serve_payload)

    s = run_session(tmp_path, {"share": "tree", **config})

    assert (s.code, s.checks()) == (code, checks)
    if code:
        assert s.record["error"]["message"] == (
            f"atomic_replace violated 1 of {checks[0][2]}, first agent 0 step 0 read "
            f"{s.run}{shared}: 1000 bytes of no whole version (blake2b)"
        )


def test_torn_read_is_the_example_before_enoent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fault_at(monkeypatch, "lstat", {11}, errno.ENOENT)
    fault_at(monkeypatch, "read_full", {11}, TORN)

    s = run_session(tmp_path, {"share": "tree"})

    assert s.checks() == [["atomic_replace", True, 46, 2], ["no_estale", True, 36, 0]]
    assert s.record["error"]["message"] == (
        "atomic_replace violated 2 of 46, first agent 0 step 0 read "
        f"{s.run}/shared/ws/d0000/f00000004: 500 of 1000 bytes"
    )


@pytest.mark.parametrize("kind", ["EMFILE", "bug"])
@pytest.mark.parametrize(
    ("name", "code", "says"),
    [
        pytest.param(
            "read_full",
            TORN,
            "atomic_replace violated 1 of 45, first agent 0 step 0 read "
            "{run}/shared/ws/d0000/f00000004: 500 of 1000 bytes",
            id="torn",
        ),
        pytest.param(
            "lstat",
            errno.ESTALE,
            "no_estale violated 1 of 36, first agent 0 step 0 lstat "
            "{run}/shared/ws/d0000/f00000000: lstat raised ESTALE",
            id="estale",
        ),
        pytest.param("lstat", None, None, id="none"),
    ],
)
def test_phase_violation_survives_a_later_shared_read_raise(
    name: str,
    code: int | None,
    says: str | None,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent's step meets a torn read or an ESTALE of the shared tree, and
    rank 0's last read of that tree in verify raises, for EMFILE or a bug. The
    run fails with `verify_mismatch` naming what the agent met, with the raise
    after it. With nothing met, the raise stays the run's error."""
    if code is not None:
        fault_at(monkeypatch, name, {11}, code)

    site = KEEP_SITES["shared"]._replace(extra={"share": "tree"})
    s, _, read = keep_session(tmp_path, monkeypatch, site, kind, False)

    error = s.record["error"]
    if says is None:
        assert (error["kind"], read[-1] in error["message"]) == ("scenario_error", True)
        return
    assert error["kind"] == "verify_mismatch"
    assert error["message"].startswith(says.format(run=s.run))
    assert later_words(kind, read[-1]) in error["message"]


# `found` is the files and bytes scanned, then `checked`, `temp_reads`, `estale`,
# `missing`, and `faults`. A temp file holds no version, so its read counts only in
# `temp_reads`, and a read that EIO ends counts only in `faults`.
@pytest.mark.parametrize(
    ("counting", "name", "code", "found"),
    [
        pytest.param(
            True, "f1", errno.ESTALE, ((1, 1000), 2, 0, 1, 0, {}), id="estale"
        ),
        pytest.param(
            True, "f1", errno.ENOENT, ((1, 1000), 2, 0, 0, 1, {}), id="enoent"
        ),
        pytest.param(
            True, "f1", errno.EIO, ((1, 1000), 1, 0, 0, 0, {"open EIO": 1}), id="eio"
        ),
        pytest.param(
            True, "f1.tmp.3", errno.ENOENT, ((1, 1000), 1, 1, 0, 0, {}), id="temp-gone"
        ),
        pytest.param(
            True,
            "f1.tmp.3",
            errno.ESTALE,
            ((1, 1000), 1, 1, 1, 0, {}),
            id="temp-estale",
        ),
        pytest.param(
            True,
            "f1.tmp.3",
            errno.EIO,
            ((1, 1000), 1, 0, 0, 0, {"open EIO": 1}),
            id="temp-eio",
        ),
        pytest.param(
            False, "f1", errno.ENOENT, ((1, 1000), 0, 0, 0, 0, {}), id="private"
        ),
    ],
)
def test_scan_tree_faults(
    counting: bool,
    name: str,
    code: int,
    found: tuple[tuple[int, int], int, int, int, int, dict[str, int]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for f in ("f0", name):
        (tmp_path / f).write_bytes(b"x" * 1000)
    open_fd = faults_module.open_fd

    def gone(path: str, *args: Any) -> int | Fault:
        if path.endswith(f"/{name}"):
            return faults_module.classify(
                OSError(code, os.strerror(code)), "open", path
            )
        return open_fd(path, *args)

    monkeypatch.setattr(faults_module, "open_fd", gone)
    faults = agent.SharedFaults()
    version = (1000, frozenset([hashlib.blake2b(b"x" * 1000).digest()]))
    tree = {str(tmp_path / f): version for f in ("f0", "f1")}
    kept = AlignedBuffer(2000 + 4096).view
    check = agent.TreeCheck(faults, tree, kept) if counting else None

    scanned = agent.scan_tree(str(tmp_path), AlignedBuffer(4096), check, "s")

    seen = (
        faults.checked,
        faults.temp_reads,
        faults.estale,
        faults.missing,
        faults.faults,
    )
    assert (scanned, *seen) == found


@pytest.mark.parametrize("shared", [False, True], ids=["private", "shared-temp"])
def test_scan_read_enoent_is_a_storage_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    """An ENOENT of the read of an open file is a storage fault. Without a
    check `scan_tree` raises it, and with one the read of a peer's temp file
    counts it in `faults`, not in `missing` or `temp_reads`."""
    path = tmp_path / "f0.tmp"
    path.write_bytes(b"x")

    def read(fd: int, view: memoryview) -> int:
        raise FileNotFoundError(errno.ENOENT, "read error")

    monkeypatch.setattr(agent, "read_full", read)
    buf = AlignedBuffer(4096)
    if shared:
        faults = agent.SharedFaults()
        check = agent.TreeCheck(faults, {}, memoryview(bytearray(4096)))
        assert agent.scan_tree(str(tmp_path), buf, check, "scan") == (0, 0)
        assert (faults.temp_reads, faults.missing, faults.faults) == (
            0,
            0,
            {"read ENOENT": 1},
        )
    else:
        with pytest.raises(ScenarioError, match="read raised ENOENT"):
            agent.scan_tree(str(tmp_path), buf, where="scan")


# A 10000-byte file read through a 4096-byte buffer comes in two full chunks and a
# final 1808-byte one, each kept at its offset, so a byte flipped in any chunk must
# change the digest. `kept` has the least room in which all three reads land.
@pytest.mark.parametrize(
    "flip",
    [
        pytest.param(None, id="whole"),
        pytest.param(100, id="first-chunk"),
        pytest.param(9000, id="last-chunk"),
    ],
)
def test_tree_read_hashes_every_chunk(flip: int | None, tmp_path: Path) -> None:
    content = bytes(agent._payload(0, 0, 10000, "binary"))
    served = bytearray(content)
    if flip is not None:
        served[flip] ^= 0xFF
    path = tmp_path / "f0"
    path.write_bytes(served)
    faults = agent.SharedFaults()
    version = (10000, frozenset([hashlib.blake2b(content).digest()]))
    kept = AlignedBuffer(3 * 4096).view
    check = agent.TreeCheck(faults, {str(path): version}, kept)

    got = check.read(str(path), AlignedBuffer(4096), "s")
    judged = check.judge()

    torn: tuple[int, str | None] = (0, None)
    if flip is not None:
        torn = (1, f"s read {path}: 10000 bytes of no whole version (blake2b)")
    seen = (got, judged, faults.checked, faults.torn, faults.first_torn)
    assert seen == (10000, 1, 1, *torn)


@pytest.mark.parametrize(
    ("counts", "atomic", "fresh", "tail"),
    [
        pytest.param(
            (3, 1, 1, 4, 2),
            (3, 2),
            (5, 4),
            "3 of 4 lstats and reads, 2 of 2 temp file reads",
            id="stale-beyond-held",
        ),
        pytest.param(
            (6, 1, 0, 2, 0),
            (6, 1),
            (6, 2),
            "6 of 7 lstats and reads",
            id="stale-within-held",
        ),
    ],
)
def test_steady_counts_each_tree_read_once_for_both_checks(
    counts: tuple[int, int, int, int, int],
    atomic: tuple[int, int],
    fresh: tuple[int, int],
    tail: str,
    tmp_path: Path,
) -> None:
    """A steady phase under `share=tree` and `search=scan` judged `counts`, the
    lstats and reads of tree files, of them the torn ones and the ones that
    found their file missing, the ESTALEs met, and the reads of peers' temp
    files, and left 1 tree read unread by EIO. Each check keeps its own counts,
    checked and violations: `atomic_replace` judged the tree reads, with the
    torn and missing ones violations and the EIO's read unjudged, and
    `no_estale` the tree reads and the temp file reads, with each ESTALE a
    violation. Both judge each tree read, so the words of the phase's storage
    error count it once, the unread read in the total, and the temp file reads,
    when the phase read one, in a unit of their own. With `stale-beyond-held`
    there are more ESTALEs than tree reads that held for `atomic_replace`, and
    with `stale-within-held` fewer."""
    ctx = RunContext(
        RankContext.resolve({}), LocalComm(), FakeClock(), print, tmp_path, "r1"
    )
    params = AgentSessionParams(share="tree", search="scan")
    checked, torn, missing, estale, temp_reads = counts
    faults = agent.SharedFaults(
        checked=checked,
        temp_reads=temp_reads,
        estale=estale,
        missing=missing,
        torn=torn,
        first_estale="agent 0 step 0 lstat /w/f0: lstat raised ESTALE",
        first_missing="agent 0 step 1 lstat /w/f1: lstat raised ENOENT",
        first_torn="agent 0 step 2 read /w/f2: 500 of 1000 bytes",
        faults={"read EIO": 1},
        fault_at={"read EIO": ("agent 0 step 2", "/w/f3")},
        unread={"read EIO": 1},
    )

    agent._record_steps(
        ctx, params, "steady", faults, agent._seen(agent.SharedFaults())
    )

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    folded = [
        (c.property, c.checked, c.violations, c.faults, c.example)
        for c in fold([], held, ctx.promises, None)
    ]
    assert (folded, outcome({}, held, [], ctx.promises)) == (
        [
            (
                "atomic_replace",
                *atomic,
                {"read EIO": 1},
                "agent 0 step 2 read /w/f2: 500 of 1000 bytes",
            ),
            (
                "no_estale",
                *fresh,
                {},
                "agent 0 step 0 lstat /w/f0: lstat raised ESTALE",
            ),
        ],
        Failure(
            kind=ErrorKind.IO_ERROR,
            message=(
                "steady faults: read EIO 1, first agent 0 step 2: read of /w/f3 raised "
                f"EIO; {tail} checked"
            ),
            rank=0,
        ),
    )


def assert_no_agent_left(forked: list[int], agents: int) -> None:
    assert len(forked) == agents
    for pid in forked:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


def present_pages(pid: int, view: memoryview) -> tuple[int, int]:
    """Return how many pages of `view` are present in the memory of process `pid`,
    by bit 63 of each entry of `/proc/<pid>/pagemap` (the kernel's
    Documentation/admin-guide/mm/pagemap.rst), and how many pages it spans."""
    page = mmap.PAGESIZE
    first = ctypes.addressof(ctypes.c_char.from_buffer(view)) // page
    pages = -(-len(view) // page)
    with open(f"/proc/{pid}/pagemap", "rb") as f:
        f.seek(first * 8)
        entries = array("Q", f.read(pages * 8))
    return sum(e >> 63 for e in entries), pages


# `kept` holds a step's reads, 2 picks of a 1000-byte file or a scan of the 10000-byte
# tree, and a 1 MiB chunk.
@pytest.mark.parametrize(
    ("agents", "search", "size", "pages"),
    [
        pytest.param(1, "pick", 1050576, 257, id="pick"),
        pytest.param(2, "pick", 1050576, 257, id="pick-2-agents"),
        pytest.param(1, "scan", 1058576, 259, id="scan"),
    ],
)
def test_setup_prefaults_kept_reads(
    agents: int, search: str, size: int, pages: int, tmp_path: Path
) -> None:
    """Setup sizes each agent's `TreeCheck.kept` for one step's reads and writes its
    every page in the process that reads into it, so no step span takes the page
    faults of a first touch."""
    extra = {"share": "tree", "agents_per_rank": agents, "search": search}
    params = AgentSessionParams.model_validate({**PARAMS, **extra})
    scenario, ctx = set_up(tmp_path, params)
    try:
        pids = scenario._workers.pids or [os.getpid()]
        kept = [env.check.kept for env in scenario._envs if env.check is not None]
        seen = [
            (len(view), *present_pages(pid, view))
            for pid, view in zip(pids, kept, strict=True)
        ]
    finally:
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)

    assert seen == [(size, pages, pages)] * agents


@pytest.mark.parametrize(
    ("world", "memory", "refused"),
    [
        pytest.param(1, 88118267, True, id="refused"),
        pytest.param(1, 88118268, False, id="fits"),
        pytest.param(2, 176236534, True, id="refused-2-per-node"),
    ],
)
def test_kept_reads_fit_memory(
    world: int,
    memory: int,
    refused: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight counts one scan of the 10000-byte tree plus 1 MiB per agent.
    A rank that fits its share of physical memory gets both kept buffers. One
    byte less per rank refuses setup with kind `context_conflict`."""
    monkeypatch.setattr(
        agent, "_preflight_facts", lambda: FACTS._replace(phys_bytes=memory)
    )
    extra = {"share": "tree", "search": "scan", "agents_per_rank": 2}
    params = AgentSessionParams.model_validate({**PARAMS, **extra})
    if not refused:
        scenario, ctx = set_up(tmp_path, params, 0, world)
        kept = [len(env.check.kept) for env in scenario._envs if env.check is not None]
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)
        assert kept == [1058576, 1058576]
        return
    with pytest.raises(StepFailed) as err:
        set_up(tmp_path, params, 0, world)
    message = (
        "agent.session rank 0 would hold about 88118268 bytes of plans and agent "
        "memory (2 agents x 10496630 each, plus 67125008 for the rank), more than "
        f"88118267, its share of the node's physical memory over {world} ranks "
        "per node. Lower agents_per_rank (2), iterations (3), episodes (1), or "
        "note_size (256). Each agent keeps 1058576 bytes for reads. Use a smaller tree"
    )
    assert (err.value.kind, err.value.message) == (ErrorKind.CONTEXT_CONFLICT, message)


def test_agents_per_rank(tmp_path: Path, forked: list[int]) -> None:
    s = run_session(tmp_path, {"agents_per_rank": 4})

    assert s.code == 0, s.record["error"]
    # Four workspaces of 10000 bytes, then 12 steps of 2000 read, 2000 edited, and
    # one 256-byte note.
    assert s.phases() == [("startup", 4, 40000), ("steady", 12, 51072)]
    sizes = {p.name: p.stat().st_size for p in (s.run / "notes").iterdir()}
    assert sizes == {f"r{g:05d}.log": 768 for g in range(4)}
    docs = [s.raw("startup"), s.raw("steady")]
    assert [d["agent_ops"] for d in docs] == [[1, 1, 1, 1], [3, 3, 3, 3]]
    assert [d["release_ns"]["n"] for d in docs] == [4, 4]
    phases = s.record["phases"]
    assert all(type(p["per_rank"][0]["start_lag_ns"]) is int for p in phases)
    assert_no_agent_left(forked, 4)


@pytest.mark.parametrize("agents", [1, 2])
def test_startup_harness(agents: int, tmp_path: Path) -> None:
    """The first startup raw file keeps what planning and starting the agents cost:
    the preflight's facts and needs, 16 processes beside the agents, each agent's
    plan of 3 steps of 266 B, 2 B for each of 4 picks, 1 B for each of 2 payload
    indices, and the 256 B note, its planning time, and its proportional set size,
    and the rank's own planning time, its time from the first fork until every
    agent was ready, 0 for one agent, which runs in the rank, and its own set
    size."""
    s = run_session(tmp_path, {"agents_per_rank": agents})

    assert s.code == 0, s.record["error"]
    harness = s.raw("startup")["harness"]
    assert sorted(harness) == [
        "agent_plan_bytes",
        "agent_plan_ns",
        "agent_pss_kib",
        "coordinator",
        "preflight",
    ]
    assert sorted(harness["preflight"]) == [
        "cgroup_room_bytes",
        "file_max",
        "files_open",
        "held_fds",
        "mem_available_bytes",
        "memory_budget_bytes",
        "memory_need_bytes",
        "node_files_need",
        "nofile_hard",
        "nofile_need",
        "nofile_soft",
        "nproc_hard",
        "nproc_need",
        "nproc_soft",
        "nproc_used",
        "phys_bytes",
        "pids_current",
        "pids_max",
        "pids_need",
        "pids_path",
        "uid",
    ]
    assert harness["preflight"]["pids_need"] == agents + 16
    assert harness["agent_plan_bytes"] == [798] * agents
    assert harness["agent_plan_ns"]["n"] == agents
    assert harness["agent_plan_ns"]["max"] > 0
    coordinator = harness["coordinator"]
    assert sorted(coordinator) == ["plan_ns", "pss_kib", "start_ns"]
    kib = [*harness["agent_pss_kib"], coordinator["pss_kib"]]
    assert len(kib) == agents + 1
    assert all(type(k) is int and k > 0 for k in kib), kib
    assert coordinator["plan_ns"] > 0
    assert (coordinator["start_ns"] > 0) == (agents > 1)
    assert "harness" not in s.raw("steady")


def test_startup_harness_without_pss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A set size is null where `/proc/self/smaps_rollup` cannot be read."""
    monkeypatch.setattr(agent, "_SMAPS_ROLLUP", str(tmp_path / "missing"))

    s = run_session(tmp_path, {"agents_per_rank": 2})

    assert s.code == 0, s.record["error"]
    harness = s.raw("startup")["harness"]
    assert harness["agent_pss_kib"] == [None, None]
    assert harness["coordinator"]["pss_kib"] is None


FACTS = agent.PreflightFacts(
    pids_max=None,
    pids_current=None,
    pids_path=None,
    uid=1000,
    nproc_soft=resource.RLIM_INFINITY,
    nproc_hard=resource.RLIM_INFINITY,
    nproc_used=None,
    nofile_soft=1 << 20,
    nofile_hard=1 << 20,
    held_fds=8,
    file_max=(1 << 63) - 1,
    files_open=0,
    phys_bytes=1 << 40,
    mem_available_bytes=None,
    cgroup_room_bytes=None,
)
CGROUP_SCAN_FAILED = (
    "agent.session rank 0 would hold about 1142948160 bytes of plans and agent "
    "memory (1 agents x 1075839296 each, plus 67108864 for the rank), more than "
    "268435456, its share of the node's cgroup memory over 1 ranks per node. Lower "
    "agents_per_rank (1), iterations (1), episodes (1), or note_size (256). Each "
    "agent keeps 1074790400 bytes for reads. Use a smaller tree"
)
CGROUP_PICK_FAILED = (
    "agent.session rank 0 would hold about 371196190 bytes of plans and agent "
    "memory (1 agents x 304087326 each, plus 67108864 for the rank), more than "
    "268435456, its share of the node's cgroup memory over 1 ranks per node. Lower "
    "agents_per_rank (1), iterations (1), episodes (1), or note_size (256). Each "
    "agent keeps 303038464 bytes for reads. Lower search_files (3)"
)


@pytest.mark.parametrize(
    ("extra", "need", "failure"),
    [
        pytest.param({}, 88142928, None, id="private-defaults"),
        pytest.param(
            {
                "share": "tree",
                "search": "scan",
                "total_bytes": "1GiB",
                "edit_files": 0,
                "iterations": 1,
                "agents_per_rank": 1,
            },
            1142948160,
            CGROUP_SCAN_FAILED,
            id="shared-scan",
        ),
        pytest.param(
            {
                "share": "tree",
                "search": "pick",
                "num_files": 4,
                "total_bytes": "384MiB",
                "size_distribution": "fixed",
                "search_files": 3,
                "edit_files": 0,
                "iterations": 1,
                "agents_per_rank": 1,
            },
            371196190,
            CGROUP_PICK_FAILED,
            id="shared-pick",
        ),
    ],
)
def test_preflight_cgroup_kept_reads(
    extra: dict[str, Any], need: int, failure: str | None
) -> None:
    """The defaults fit 256 MiB. A shared scan adds the 1 GiB tree and a 1 MiB
    chunk to the rank's memory need, which exceeds the cgroup's room.
    A shared pick exceeds the same room with three 96 MiB files and a 1 MiB chunk."""
    params = AgentSessionParams.model_validate(extra)
    verdict = agent._preflight_verdict(
        FACTS._replace(cgroup_room_bytes=268435456), params, 1, 0
    )

    assert verdict.failure == failure
    assert verdict.needs["memory_need_bytes"] == need
    assert verdict.needs["memory_budget_bytes"] == 268435456


@pytest.mark.parametrize(
    ("tree_args", "failure"),
    [
        pytest.param(["--set", "total_bytes=1GiB"], CGROUP_SCAN_FAILED, id="refused"),
        pytest.param(
            ["--set", "total_bytes=10KiB", "--set", "num_files=20"], None, id="fits"
        ),
    ],
)
def test_run_shared_scan_cgroup_memory(
    tree_args: list[str],
    failure: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A shared scan that exceeds the cgroup's room exits 2 before it builds the
    source tree. A small shared scan runs to completion with the same room."""
    facts = agent._preflight_facts
    monkeypatch.setattr(
        agent,
        "_preflight_facts",
        lambda: facts()._replace(mem_available_bytes=None, cgroup_room_bytes=268435456),
    )
    target = tmp_path / "target"
    target.mkdir()

    def refuse_large_build(*args: Any, **kwargs: Any) -> NoReturn:
        pytest.fail("preflight let the 1 GiB source tree reach its builder")

    if failure is not None:
        monkeypatch.setattr(agent, "build_tree", refuse_large_build)
    code = main(
        [
            "run",
            "agent.session",
            "--target",
            str(target),
            "--out",
            str(tmp_path / "out"),
            "--json",
            "--set",
            "share=tree",
            "--set",
            "search=scan",
            "--set",
            "edit_files=0",
            "--set",
            "iterations=1",
            "--set",
            "agents_per_rank=1",
            *tree_args,
        ]
    )
    record = json.loads(capsys.readouterr().out)

    if failure is None:
        assert (code, record["status"], record["error"]) == (0, "ok", None)
    else:
        assert (code, record["error"]) == (
            2,
            {
                "kind": "context_conflict",
                "message": failure,
                "rank": 0,
                "capability": None,
            },
        )
        assert list(target.iterdir()) == []


PIDS: dict[str, Any] = {
    "pids_max": 1000,
    "pids_current": 12,
    "pids_path": "/sys/fs/cgroup/job",
}
NPROC: dict[str, Any] = {"nproc_used": 200, "nproc_soft": 1100}
A1024: dict[str, Any] = {"agents_per_rank": 1024}
PIDS_FAILED = (
    "agent.session rank 0 would start 1040 processes on its node (1024 agents x 1 "
    "ranks per node + 16), but cgroup /sys/fs/cgroup/job allows 988 more (pids.max "
    "1000, pids.current 12). Lower agents_per_rank or raise the job's pids limit"
)


def memory_failed(
    need: int,
    agents: int,
    rank_bytes: int,
    budget: int,
    which: str,
    ranks: int = 1,
    agent_bytes: int = 19217184,
) -> str:
    """The memory check's failure at the default params, where a forked agent
    holds 19217184 bytes."""
    return (
        f"agent.session rank 0 would hold about {need} bytes of plans and agent "
        f"memory ({agents} agents x {agent_bytes} each, plus {rank_bytes} for the "
        "rank), "
        f"more than {budget}, its share of the node's {which} memory over {ranks} "
        f"ranks per node. Lower agents_per_rank ({agents}), iterations (30000), "
        "episodes (1), or note_size (256)"
    )


# At the default params an agent holds 9060000 bytes of plan, 720000 of op samples,
# and a 1 MiB chunk, and the rank 64 MiB and a payload stream of 10205488 bytes, the
# largest file's 637843 bytes and 15 steps of that size. A forked agent adds 8 MiB,
# and the rank 720000 bytes of op samples per forked agent.
@pytest.mark.parametrize(
    ("extra", "ranks", "facts", "failure", "raises"),
    [
        pytest.param(A1024, 1, PIDS, PIDS_FAILED, {}, id="pids"),
        pytest.param(
            {"agents_per_rank": 512, "start_method": "git_worktree"},
            1,
            PIDS,
            "agent.session rank 0 would start 1040 processes on its node (512 agents "
            "x 1 ranks per node x 2 for git + 16), but cgroup /sys/fs/cgroup/job "
            "allows 988 more (pids.max 1000, pids.current 12). Lower agents_per_rank "
            "or raise the job's pids limit",
            {},
            id="pids-git",
        ),
        pytest.param(
            A1024, 1, {**PIDS, "pids_max": 1052}, None, {}, id="pids-boundary"
        ),
        pytest.param(
            A1024,
            1,
            {**PIDS, "pids_max": 1051},
            "agent.session rank 0 would start 1040 processes on its node (1024 agents "
            "x 1 ranks per node + 16), but cgroup /sys/fs/cgroup/job allows 1039 more "
            "(pids.max 1051, pids.current 12). Lower agents_per_rank or raise the "
            "job's pids limit",
            {},
            id="pids-boundary-less-one",
        ),
        pytest.param(
            A1024,
            1,
            {**NPROC, "nproc_hard": 4096},
            None,
            {"RLIMIT_NPROC": 1240},
            id="nproc-raise",
        ),
        pytest.param(
            A1024,
            1,
            NPROC,
            None,
            {"RLIMIT_NPROC": 1240},
            id="nproc-raise-under-unlimited",
        ),
        pytest.param(
            A1024,
            1,
            {**NPROC, "nproc_soft": 1239},
            None,
            {"RLIMIT_NPROC": 1240},
            id="nproc-raise-boundary",
        ),
        pytest.param(
            A1024, 1, {**NPROC, "nproc_soft": 1240}, None, {}, id="nproc-soft-holds"
        ),
        pytest.param(
            A1024,
            1,
            {**NPROC, "nproc_hard": 1240},
            None,
            {"RLIMIT_NPROC": 1240},
            id="nproc-boundary",
        ),
        pytest.param(
            A1024,
            1,
            {**NPROC, "nproc_hard": 1200},
            "agent.session rank 0 would run 1240 processes as uid 1000 (200 now, "
            "1040 more), above the hard RLIMIT_NPROC 1200. Lower agents_per_rank or "
            "raise it with ulimit -Hu",
            {},
            id="nproc",
        ),
        pytest.param(
            A1024,
            1,
            {"nofile_soft": 1024, "nofile_hard": 524288},
            None,
            {"RLIMIT_NOFILE": 1096},
            id="nofile-raise",
        ),
        pytest.param(
            A1024,
            1,
            {"nofile_soft": 1095, "nofile_hard": 1096},
            None,
            {"RLIMIT_NOFILE": 1096},
            id="nofile-boundary",
        ),
        pytest.param(
            A1024,
            1,
            {"nofile_soft": 1096, "nofile_hard": 1096},
            None,
            {},
            id="nofile-soft-holds",
        ),
        pytest.param(
            A1024,
            1,
            {"nofile_soft": 1024, "nofile_hard": 1024},
            "agent.session rank 0 needs 1096 open files in one process (1024 agent "
            "sockets beside the 8 descriptors the rank holds), above the hard "
            "RLIMIT_NOFILE 1024. Raise it with ulimit -Hn",
            {},
            id="nofile-sockets",
        ),
        # The rank needs 74 files: 8 held, 2 sockets, and 64. An agent needs 68: 4
        # kept and 64, since `reserve_fds` makes room for the 2 steps of 3 files
        # that durability none keeps open.
        pytest.param(
            {
                "agents_per_rank": 2,
                "durability": "none",
                "iterations": 2,
                "start_method": "hardlink",
            },
            1,
            {"nofile_soft": 73, "nofile_hard": 73},
            "agent.session rank 0 needs 74 open files in one process (2 agent "
            "sockets beside the 8 descriptors the rank holds), above the hard "
            "RLIMIT_NOFILE 73. Raise it with ulimit -Hn",
            {},
            id="nofile-sockets-under-none",
        ),
        # Durability none keeps up to 90000 files open in an agent, which
        # `reserve_fds` makes room for, so only the node's count holds them.
        pytest.param(
            {"agents_per_rank": 2, "durability": "none"},
            1,
            {"nofile_soft": 65536, "nofile_hard": 65536},
            None,
            {},
            id="nofile-deferred-left-to-reserve",
        ),
        pytest.param(
            A1024,
            1,
            {"file_max": 65536, "files_open": 1000},
            "agent.session rank 0 needs about 70728 open files on its node (1 ranks "
            "per node x (1096 + 1024 agents x 68)), but the node allows 64536 more "
            "(fs.file-max 65536, 1000 open). Lower agents_per_rank, or iterations "
            "under durability=none",
            {},
            id="node-files",
        ),
        pytest.param(
            A1024,
            1,
            {"file_max": 71728, "files_open": 1000},
            None,
            {},
            id="node-files-boundary",
        ),
        pytest.param(
            A1024,
            2,
            {"file_max": 142455, "files_open": 1000},
            "agent.session rank 0 needs about 141456 open files on its node (2 ranks "
            "per node x (1096 + 1024 agents x 68)), but the node allows 141455 more "
            "(fs.file-max 142455, 1000 open). Lower agents_per_rank, or iterations "
            "under durability=none",
            {},
            id="node-files-two-ranks",
        ),
        pytest.param(
            A1024,
            1,
            {"phys_bytes": 16 << 30},
            memory_failed(20492990768, 1024, 814594352, 16 << 30, "physical"),
            {},
            id="memory-physical",
        ),
        pytest.param(
            A1024, 1, {"phys_bytes": 20492990768}, None, {}, id="memory-boundary"
        ),
        pytest.param(
            A1024,
            1,
            {"phys_bytes": 20492990767},
            memory_failed(20492990768, 1024, 814594352, 20492990767, "physical"),
            {},
            id="memory-boundary-less-one",
        ),
        pytest.param(
            {"agents_per_rank": 512},
            1,
            {"mem_available_bytes": 8 << 30},
            memory_failed(10285152560, 512, 445954352, 8 << 30, "available"),
            {},
            id="memory-available",
        ),
        pytest.param(
            {"agents_per_rank": 512},
            1,
            {"mem_available_bytes": 8 << 30, "cgroup_room_bytes": 7 << 30},
            memory_failed(10285152560, 512, 445954352, 7 << 30, "cgroup"),
            {},
            id="memory-cgroup",
        ),
        pytest.param(
            {"agents_per_rank": 512},
            2,
            {"phys_bytes": 2 * 10285152559},
            memory_failed(10285152560, 512, 445954352, 10285152559, "physical", 2),
            {},
            id="memory-two-ranks",
        ),
        pytest.param({}, 1, {"phys_bytes": 88142928}, None, {}, id="memory-one-agent"),
        pytest.param(
            {},
            1,
            {"phys_bytes": 88142927},
            memory_failed(
                88142928, 1, 77314352, 88142927, "physical", agent_bytes=10828576
            ),
            {},
            id="memory-one-agent-less-one",
        ),
        pytest.param(
            A1024,
            1,
            {**PIDS, "nofile_soft": 1024, "nofile_hard": 1024, "phys_bytes": 1 << 34},
            PIDS_FAILED,
            {},
            id="order",
        ),
        pytest.param(
            {"durability": "close"},
            1,
            {
                "pids_max": 200,
                "pids_current": 100,
                "pids_path": "/sys/fs/cgroup/job",
                "nofile_soft": 256,
                "nofile_hard": 256,
                "phys_bytes": 1 << 30,
            },
            None,
            {},
            id="one-agent",
        ),
    ],
)
def test_preflight_verdict(
    extra: dict[str, Any],
    ranks: int,
    facts: dict[str, Any],
    failure: str | None,
    raises: dict[str, int],
) -> None:
    """The preflight fails the first check of pids, nproc, open files per process
    and per node, and memory whose need is above what the node allows, and
    otherwise raises each soft limit below its need."""
    params = AgentSessionParams.model_validate(extra)

    verdict = agent._preflight_verdict(FACTS._replace(**facts), params, ranks, 0)

    assert (verdict.failure, verdict.raises) == (failure, raises)


@pytest.mark.parametrize(
    ("extra", "need"),
    [
        pytest.param({"durability": "close"}, 145, id="rank"),
        pytest.param({}, 1145, id="startup"),
        pytest.param({"agents_per_rank": 2}, 2210, id="startup-forked"),
        pytest.param({"start_method": "copy_file_range"}, 1145, id="copy-file-range"),
        pytest.param({"start_method": "reflink"}, 1145, id="reflink"),
        pytest.param({"start_method": "untar"}, 1145, id="untar"),
        pytest.param({"share": "dir"}, 1145, id="dir"),
        pytest.param(
            {"start_method": "hardlink", "num_files": 100000}, 175, id="hardlink"
        ),
        pytest.param({"share": "tree"}, 175, id="tree"),
        pytest.param({"probes": ["append"], "probe_ops": 5000}, 5145, id="append"),
        pytest.param({"probes": ["edit"], "probe_ops": 5000}, 5145, id="edit"),
        pytest.param({"probes": ["read"], "probe_ops": 100000}, 1145, id="read"),
        pytest.param({"iterations": 30000}, 90145, id="steady"),
        pytest.param({"tree_profile": "repo-medium@1"}, 2242, id="profile"),
    ],
)
def test_preflight_node_files(extra: dict[str, Any], need: int) -> None:
    """The node needs the rank's 8 held descriptors, its agents' sockets, and 64,
    and each agent's descriptors, the rank's 8 when it is the agent or a forked
    agent's 4, plus 64, and under durability=none the files the agent keeps open
    until a phase ends: the most of a start's copied files under private and dir,
    1000, or the 2097 of the `repo-medium@1` tree profile, an append or edit
    probe phase's ops, and a steady phase's note and 2 edits per step. One
    process's own need leaves those files to `reserve_fds`."""
    params = AgentSessionParams.model_validate(
        {"durability": "none", "iterations": 10, **extra}
    )

    verdict = agent._preflight_verdict(FACTS, params, 1, 0)

    assert verdict.needs["node_files_need"] == need


# One agent's plan holds 3 steps of 266 B, or 260 B without edits, its op samples
# 72 B, and its chunk 1 MiB, beside the rank's 64 MiB and its payload stream.
@pytest.mark.parametrize(
    ("extra", "stream", "need"),
    [
        pytest.param({}, 16000, 68174310, id="small-files"),
        pytest.param(
            {"num_files": 4, "total_bytes": 6 << 20}, 17301504, 85459814, id="large"
        ),
        pytest.param({"edit_files": 0}, 0, 68158292, id="no-edits"),
    ],
)
def test_preflight_counts_the_payload_stream(
    extra: dict[str, Any],
    stream: int,
    need: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memory need holds the payload stream that the rank makes before its
    agents start: the largest file and 15 steps of its size, at most 1 MiB each,
    and nothing without edits."""
    plan = AgentSession._plan_before_fork
    made: list[int] = []

    def plan_and_measure(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        plan(self, ctx, params)
        made.append(len(self._payloads))

    monkeypatch.setattr(AgentSession, "_plan_before_fork", plan_and_measure)
    s = run_session(tmp_path, extra)

    preflight = s.raw("startup")["harness"]["preflight"]
    assert (made, preflight["memory_need_bytes"]) == ([stream], need)


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({}, id="defaults"),
        pytest.param(
            {"num_files": 70000, "total_bytes": 70000, "episodes": 2, "cleanup": True},
            id="wide-picks",
        ),
        pytest.param({"think_ms": 1.0}, id="gaps"),
        pytest.param({"num_files": 65536, "total_bytes": 65536}, id="short-picks"),
        pytest.param(
            {"think_dist": "profile", "think_profile": "test-gaps"},
            id="profile-gaps",
        ),
        pytest.param({"memory_scan": True, "memory_files": 3}, id="memory-picks"),
        pytest.param({"memory_scan": True, "memory_files": 9}, id="memory-all"),
    ],
)
def test_plan_bytes_match_a_built_plan(extra: dict[str, Any], think_dir: Path) -> None:
    """The preflight's plan size of a run of 5 agents equals the arrays
    `_compact_plan` builds, also with the memory scan's picks of 3 agents, or of
    all 5 when `memory_files` is more."""
    install_gaps(think_dir, 1)
    params = AgentSessionParams.model_validate({**PARAMS, **extra})

    assert agent._plan_bytes(params, 5) == agent._compact_plan(params, 0, 5).nbytes


def write_cgroup_files(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)


V1_PIDS = (
    "30 25 0:26 / /sys/fs/cgroup/pids rw,relatime shared:12 - cgroup cgroup rw,pids\n"
)
V1_CPU = (
    "31 25 0:27 / /sys/fs/cgroup/cpu rw,relatime shared:13 - cgroup cgroup rw,cpu\n"
)
V2_UNIFIED = (
    "32 25 0:28 / /sys/fs/cgroup/unified rw,relatime shared:14 - cgroup2 cgroup2 rw\n"
)


@pytest.mark.parametrize(
    ("files", "room"),
    [
        pytest.param(
            {
                "proc/self/cgroup": "0::/job/step\n",
                "sys/fs/cgroup/job/step/pids.max": "80\n",
                "sys/fs/cgroup/job/step/pids.current": "10\n",
                "sys/fs/cgroup/job/pids.max": "100\n",
                "sys/fs/cgroup/job/pids.current": "40\n",
                "sys/fs/cgroup/pids.max": "1000\n",
                "sys/fs/cgroup/pids.current": "900\n",
                "sys/fs/pids.max": "1\n",
                "sys/fs/pids.current": "1\n",
            },
            (100, 40, "sys/fs/cgroup/job"),
            id="v2",
        ),
        pytest.param(
            {
                "proc/self/cgroup": "0::/job/step\n",
                "sys/fs/cgroup/job/step/pids.max": "max\n",
                "sys/fs/cgroup/job/step/pids.current": "5\n",
            },
            None,
            id="v2-unlimited",
        ),
        pytest.param(
            {
                "proc/self/cgroup": "0::/job/step\n",
                "sys/fs/cgroup/job/step/pids.max": "max\n",
                "sys/fs/cgroup/job/step/pids.current": "5\n",
                "sys/fs/cgroup/job/pids.max": "50\n",
                "sys/fs/cgroup/job/pids.current": "20\n",
            },
            (50, 20, "sys/fs/cgroup/job"),
            id="v2-limit-above",
        ),
        pytest.param(
            {
                "proc/self/mountinfo": V1_PIDS,
                "proc/self/cgroup": "3:pids:/job/step\n0::/\n",
                "sys/fs/cgroup/pids/job/step/pids.max": "64\n",
                "sys/fs/cgroup/pids/job/step/pids.current": "10\n",
            },
            (64, 10, "sys/fs/cgroup/pids/job/step"),
            id="v1",
        ),
        pytest.param(
            {
                "proc/self/mountinfo": V1_PIDS + V2_UNIFIED,
                "proc/self/cgroup": "3:pids:/job/step\n0::/job/step\n",
                "sys/fs/cgroup/pids/job/step/pids.max": "64\n",
                "sys/fs/cgroup/pids/job/step/pids.current": "10\n",
            },
            (64, 10, "sys/fs/cgroup/pids/job/step"),
            id="hybrid",
        ),
        pytest.param(
            {
                "proc/self/mountinfo": V1_CPU + V1_PIDS,
                "proc/self/cgroup": "3:pids:/job/step\n4:cpu:/job/step\n",
                "sys/fs/cgroup/pids/job/step/pids.max": "64\n",
                "sys/fs/cgroup/pids/job/step/pids.current": "10\n",
            },
            (64, 10, "sys/fs/cgroup/pids/job/step"),
            id="v1-beside-cpu",
        ),
        pytest.param(
            {
                "proc/self/mountinfo": V1_CPU,
                "proc/self/cgroup": "3:pids:/job/step\n4:cpu:/job/step\n0::/job/step\n",
                "sys/fs/cgroup/job/step/pids.max": "64\n",
                "sys/fs/cgroup/job/step/pids.current": "10\n",
            },
            None,
            id="v1-unmounted",
        ),
    ],
)
def test_preflight_cgroup_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    room: tuple[int, int, str] | None,
) -> None:
    """The pids limit is the level with the least room, of the rank's cgroup and
    the levels above it up to the mount point, where `pids.max` is a number, on
    the v1 hierarchy that holds `pids` when there is one, and None when no mount
    of that hierarchy shows the cgroup."""
    write_cgroup_files(tmp_path, files)
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)

    found = agent._cgroup_room("pids")

    assert found == (None if room is None else (*room[:2], tmp_path / room[2]))


def test_preflight_cgroup_memory_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The memory a cgroup uses leaves out its page cache, which the kernel can
    reclaim, but not its shmem: 946909184 bytes less 943718400 of `file` plus
    104857600 of `shmem`."""
    write_cgroup_files(
        tmp_path,
        {
            "proc/self/cgroup": "0::/job/step\n",
            "sys/fs/cgroup/job/step/memory.max": "1073741824\n",
            "sys/fs/cgroup/job/step/memory.current": "946909184\n",
            "sys/fs/cgroup/job/step/memory.stat": (
                "anon 548864\nfile 943718400\nshmem 104857600\n"
            ),
        },
    )
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)

    found = agent._cgroup_room("memory")

    assert found == (1073741824, 108048384, tmp_path / "sys/fs/cgroup/job/step")


@pytest.mark.parametrize(
    ("soft", "euid", "used"),
    [
        pytest.param(4096, 1000, 7, id="binds"),
        pytest.param(resource.RLIM_INFINITY, 1000, None, id="unlimited"),
        pytest.param(4096, 0, None, id="root"),
    ],
)
def test_preflight_counts_threads_only_when_nproc_binds(
    monkeypatch: pytest.MonkeyPatch, soft: int, euid: int, used: int | None
) -> None:
    """The threads of the rank's uid are counted only under a finite soft
    `RLIMIT_NPROC`, which binds no process of root."""
    real = resource.getrlimit
    nproc = (soft, resource.RLIM_INFINITY)
    monkeypatch.setattr(
        resource,
        "getrlimit",
        lambda r: nproc if r == resource.RLIMIT_NPROC else real(r),
    )
    monkeypatch.setattr(os, "geteuid", lambda: euid)
    monkeypatch.setattr(agent, "_uid_threads", lambda uid: 7)

    assert agent._preflight_facts().nproc_used == used


@pytest.mark.parametrize(
    ("meminfo", "available"),
    [
        pytest.param("MemTotal: 8192 kB\nMemAvailable: 2048 kB\n", 2097152, id="read"),
        pytest.param("MemTotal: 8192 kB\nMemFree: 1024 kB\n", None, id="absent"),
    ],
)
def test_preflight_reads_memory(
    monkeypatch: pytest.MonkeyPatch, meminfo: str, available: int | None
) -> None:
    """The facts hold `MemAvailable` in bytes, None on a kernel whose
    `/proc/meminfo` lacks it, and the cgroup's room, its `memory.max` less the
    `memory.current` that `_cgroup_room` gives."""

    def fake_host_value(path: str | os.PathLike[str]) -> str:
        return meminfo if str(path) == "/proc/meminfo" else host_value(path)

    monkeypatch.setattr(agent, "host_value", fake_host_value)
    rooms = {"memory": (1073741824, 108048384, Path("/sys/fs/cgroup/job"))}
    monkeypatch.setattr(agent, "_cgroup_room", rooms.get)

    facts = agent._preflight_facts()

    assert (facts.mem_available_bytes, facts.cgroup_room_bytes) == (
        available,
        965693440,
    )


def test_uid_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every thread of a process of the uid counts, and neither a process of
    another uid nor one gone before its read does. No process has pid 999999999,
    above the largest pid_max, 2^22 (proc(5))."""
    real = os.listdir
    pids = [str(os.getpid()), "999999999", "self"]
    monkeypatch.setattr(
        os, "listdir", lambda path: pids if path == "/proc" else real(path)
    )
    hold = threading.Event()
    thread = threading.Thread(target=hold.wait)
    thread.start()
    try:
        threads = len(real("/proc/self/task"))
        counts = [agent._uid_threads(os.getuid()), agent._uid_threads(os.getuid() + 1)]
    finally:
        hold.set()
        thread.join()

    assert counts == [threads, 0]
    assert threads >= 2


@pytest.mark.parametrize(
    ("extra", "nodes", "start"),
    [
        pytest.param({}, 1, "18 processes on its node (1 agents x 2", id="one-node"),
        # Rank 0 then misses the shared marker that rank 1 never made.
        pytest.param(
            {"setup_rank": 1, "share": "tree"},
            1,
            "18 processes on its node (1 agents x 2",
            id="setup-rank-1",
        ),
        # Rank 0 then misses the rank marker of its probe peer, rank 1.
        pytest.param(
            {"probes": ["stat"], "probe_root": "workspace"},
            2,
            "17 processes on its node (1 agents x 1",
            id="private-probes",
        ),
    ],
)
def test_preflight_refusal_fails_every_rank(
    extra: dict[str, Any],
    nodes: int,
    start: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When only rank 1's node lacks room, every rank fails with rank 1's
    refusal, not with a lower rank's miss of the markers rank 1 never wrote, and
    setup builds nothing."""
    verdict = agent._preflight_verdict
    small: dict[str, Any] = {
        "pids_max": 20,
        "pids_current": 12,
        "pids_path": "/sys/fs/cgroup/job",
    }

    def rank_1_lacks_pids(
        facts: agent.PreflightFacts,
        params: AgentSessionParams,
        n: int,
        rank: int,
        agents: int,
    ) -> agent.PreflightVerdict:
        found = facts._replace(**small) if rank == 1 else facts
        return verdict(found, params, n, rank, agents)

    monkeypatch.setattr(agent, "_preflight_verdict", rank_1_lacks_pids)
    codes, record = run_thread_ranks(2, tmp_path, {"keep": False, **extra}, nodes)

    assert (codes, record["error"]) == (
        {0: 2, 1: 2},
        {
            "kind": "context_conflict",
            "message": f"agent.session rank 1 would start {start} ranks per node + "
            "16), but cgroup /sys/fs/cgroup/job allows 8 more (pids.max 20, "
            "pids.current 12). Lower agents_per_rank or raise the job's pids limit",
            "rank": 1,
            "capability": None,
        },
    )
    assert os.listdir(tmp_path / "target") == []


def raise_limits(
    monkeypatch: pytest.MonkeyPatch, refuse: bool
) -> tuple[list[tuple[int, tuple[int, int]]], AgentSessionParams]:
    """Give the preflight soft limits below what 1024 agents need, a hard
    `RLIMIT_NOFILE` of 524288 and an unlimited hard `RLIMIT_NPROC`, and record
    each `setrlimit`, which raises `ValueError` with `refuse`."""
    calls: list[tuple[int, tuple[int, int]]] = []

    def setrlimit(limit: int, values: tuple[int, int]) -> None:
        calls.append((limit, values))
        if refuse:
            raise ValueError("not allowed to raise maximum limit")

    facts = FACTS._replace(**NPROC, nofile_soft=1024, nofile_hard=524288)
    monkeypatch.setattr(agent, "_preflight_facts", lambda: facts)
    monkeypatch.setattr(resource, "setrlimit", setrlimit)
    return calls, AgentSessionParams.model_validate(A1024)


def test_preflight_raises_soft_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A soft limit below a need that the hard limit holds is raised to the need,
    once, before any agent forks."""
    calls, params = raise_limits(monkeypatch, refuse=False)

    doc = agent._preflight(RankContext.resolve({}), params)

    assert calls == [
        (resource.RLIMIT_NPROC, (1240, resource.RLIM_INFINITY)),
        (resource.RLIMIT_NOFILE, (1096, 524288)),
    ]
    assert (doc["nofile_soft"], doc["nofile_need"]) == (1024, 1096)


@pytest.mark.parametrize(
    ("nproc_soft", "message"),
    [
        pytest.param(
            1100,
            "agent.session rank 0 needs a soft RLIMIT_NPROC of 1240, but setrlimit "
            "refused to raise it from 1100. Raise it before the job starts",
            id="nproc",
        ),
        pytest.param(
            1240,
            "agent.session rank 0 needs a soft RLIMIT_NOFILE of 1096, but setrlimit "
            "refused to raise it from 1024. Raise it before the job starts",
            id="nofile",
        ),
    ],
)
def test_preflight_setrlimit_refused(
    monkeypatch: pytest.MonkeyPatch, nproc_soft: int, message: str
) -> None:
    """A soft limit that setrlimit refuses to raise fails the rank, naming the
    soft limit it had."""
    _, params = raise_limits(monkeypatch, refuse=True)
    facts = agent._preflight_facts()._replace(nproc_soft=nproc_soft)
    monkeypatch.setattr(agent, "_preflight_facts", lambda: facts)

    with pytest.raises(ContextConflict) as err:
        agent._preflight(RankContext.resolve({}), params)

    assert err.value.message == message


def test_agents_plan_their_own_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """Each forked agent plans its own steps after the fork, so the rank plans
    none."""
    planned = tmp_path / "planned"
    compact = agent._compact_plan

    def note_planner(
        params: AgentSessionParams, g: int, agents: int
    ) -> agent._CompactPlan:
        with planned.open("a") as f:
            f.write(f"{os.getpid()} {g}\n")
        return compact(params, g, agents)

    monkeypatch.setattr(agent, "_compact_plan", note_planner)
    params = AgentSessionParams.model_validate(PARAMS | {"agents_per_rank": 2})
    scenario, ctx = set_up(tmp_path, params)
    try:
        pids = list(scenario._workers.pids)
    finally:
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)

    assert sorted(planned.read_text().splitlines()) == [
        f"{pids[0]} 0",
        f"{pids[1]} 1",
    ]
    assert_no_agent_left(forked, 2)


def test_agent_dies_while_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """An agent that dies while it plans fails setup with its index, as a lost
    rank."""
    compact = agent._compact_plan

    def exit_agent1(
        params: AgentSessionParams, g: int, agents: int
    ) -> agent._CompactPlan:
        if g == 1:
            os._exit(7)
        return compact(params, g, agents)

    monkeypatch.setattr(agent, "_compact_plan", exit_agent1)

    s = run_session(tmp_path, {"agents_per_rank": 2, "keep": False})

    error = s.record["error"]
    assert (s.code, error["kind"], s.phases()) == (4, "rank_lost", [])
    pattern = r"agent 1 \(pid \d+\) died with exit 7 in setup"
    assert re.fullmatch(pattern, error["message"]), error["message"]
    assert_no_agent_left(forked, 2)


def plant_prism(path: str) -> None:
    raise ScenarioError(ErrorKind.IO_ERROR, "planted")


def plant_oserror(path: str) -> None:
    raise OSError(5, "planted")


def plant_kill(path: str) -> None:
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize(
    ("plant", "kind", "message"),
    [
        pytest.param(plant_prism, "io_error", "agent 1: planted", id="prism"),
        pytest.param(
            plant_oserror,
            "scenario_error",
            r"agent 1: \[Errno 5\] planted",
            id="raises",
        ),
        pytest.param(
            plant_kill,
            "rank_lost",
            r"agent 1 \(pid \d+\) died with signal 9 in phase startup",
            id="killed",
        ),
    ],
)
def test_agent_failure(
    plant: Callable[[str], None],
    kind: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forked: list[int],
) -> None:
    def fail_agent1(path: str) -> os.stat_result:
        if "/rank1/ws/" in path:
            plant(path)
        return os.lstat(path)

    monkeypatch.setattr(agent, "os", OsWith(lstat=fail_agent1))

    s = run_session(tmp_path, {"agents_per_rank": 2, "keep": False})

    error = s.record["error"]
    assert (s.code, error["kind"]) == (4, kind)
    assert re.fullmatch(message, error["message"]), error["message"]
    assert_no_agent_left(forked, 2)
    assert os.listdir(tmp_path / "target") == []


def test_first_agent_failure_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """When two agents fail with different messages, the run reports agent 0's,
    with agent 1's in its notes."""

    def fail_both(path: str) -> os.stat_result:
        for g in (0, 1):
            if f"/rank{g}/ws/" in path:
                raise ScenarioError(ErrorKind.IO_ERROR, f"planted in rank{g}")
        return os.lstat(path)

    monkeypatch.setattr(agent, "os", OsWith(lstat=fail_both))

    s = run_session(tmp_path, {"agents_per_rank": 2, "keep": False})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": "agent 0: planted in rank0; also failed, io_error: agent 1: "
            "planted in rank1",
            "rank": 0,
            "capability": None,
        },
    )
    assert_no_agent_left(forked, 2)


def test_agent_killed_after_its_phases_fails_verify(
    tmp_path: Path, forked: list[int], in_step_order: StepOrder
) -> None:
    """An agent waits after its last phase until its rank asks it to verify, and
    one killed while it waits fails verify with its own agent index, 3 for the
    second agent of rank 1. The ranks are set up in step order."""
    params = AgentSessionParams.model_validate(PARAMS | {"agents_per_rank": 2})
    (first, first_ctx), (scenario, ctx) = in_step_order(
        [functools.partial(set_up, tmp_path, params, r, 2) for r in range(2)]
    )
    pid = scenario._workers.pids[1]
    try:
        run_phase(scenario, ctx, params, "startup")
        run_phase(scenario, ctx, params, "steady")
        os.kill(pid, signal.SIGKILL)
        with pytest.raises(PrismError) as raised:
            scenario.verify(ctx, params)
    finally:
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)
        first.release(first_ctx, params)
        first.teardown(first_ctx, params)

    expected = f"agent 3 (pid {pid}) died with signal 9 in verify"
    assert (raised.value.kind.value, raised.value.message) == (
        "rank_lost",
        expected,
    )
    assert_no_agent_left(forked, 4)


def test_agent_verify_wait_sees_a_lost_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """Agent 1 never answers verify, and the hub's liveness probe that setup gave
    the agents finds rank 1 lost: the rank's verify ends with that `RankLost`,
    though no phase window of the agents holds a hub check."""
    lost = threading.Event()

    def check_alive(self: LocalComm) -> None:
        if lost.is_set():
            raise RankLost(1)

    notes = AgentSession._verify_notes

    def hang(self: AgentSession, params: Any, g: int, *args: Any) -> None:
        if g == 1:
            # Blocks until release kills the agent.
            select.select([], [], [])
        notes(self, params, g, *args)

    monkeypatch.setattr(LocalComm, "check_alive", check_alive)
    monkeypatch.setattr(workers, "HUB_CHECK_S", 0.05)
    monkeypatch.setattr(AgentSession, "_verify_notes", hang)
    params = AgentSessionParams.model_validate(PARAMS | {"agents_per_rank": 2})
    scenario, ctx = set_up(tmp_path, params)
    raised: list[BaseException] = []

    def verify() -> None:
        try:
            scenario.verify(ctx, params)
        except BaseException as err:  # noqa: BLE001, the test reads it
            raised.append(err)

    try:
        run_phase(scenario, ctx, params, "startup")
        run_phase(scenario, ctx, params, "steady")
        lost.set()
        waiter = threading.Thread(target=verify, daemon=True)
        waiter.start()
        waiter.join(HANG_S)
    finally:
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)

    assert [(type(err), str(err)) for err in raised] == [(RankLost, "lost rank 1")]
    assert_no_agent_left(forked, 2)


def test_verify_reports_the_lowest_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agents verify at once, and the run names the file of the lowest agent whose
    files differ, whichever agent answered first."""

    def flip(run: Path) -> None:
        for g in (2, 3):
            flip_byte_at(run / f"rank{g}" / "ws" / "d0000" / "f00000000")

    before_verify(monkeypatch, flip)

    s = run_session(tmp_path, {"agents_per_rank": 4})

    error = s.record["error"]
    differs = f"{s.run}/rank2/ws/d0000/f00000000 differs from the tree with the "
    differs += "replayed edits (blake2b)"
    assert (s.code, error["kind"], error["message"]) == (4, "verify_mismatch", differs)


def test_verify_agent_error_keeps_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that differs fails the run with `verify_mismatch`, and each error
    that an agent raised in verify follows it with its own kind and message, in
    agent order."""
    notes = AgentSession._verify_notes

    def fail_notes(self: AgentSession, params: Any, g: int, *args: Any) -> None:
        if g in (1, 2):
            raise ScenarioError(ErrorKind.IO_ERROR, f"planted in agent {g}")
        notes(self, params, g, *args)

    monkeypatch.setattr(AgentSession, "_verify_notes", fail_notes)
    before_verify(
        monkeypatch, lambda run: flip_byte_at(run / "rank0/ws/d0000/f00000000")
    )

    s = run_session(tmp_path, {"agents_per_rank": 3})

    differs = f"{s.run}/rank0/ws/d0000/f00000000 differs from the tree with the "
    differs += "replayed edits (blake2b)"
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{differs}; rank 0 also failed, io_error: planted in agent "
            "1; also failed, io_error: planted in agent 2",
            "rank": 0,
            "capability": None,
        },
    )


def kill_in_verify(monkeypatch: pytest.MonkeyPatch, dead: int) -> None:
    """Make agent `dead`'s process die by SIGKILL when it verifies its notes."""
    notes = AgentSession._verify_notes

    def die(self: AgentSession, params: Any, g: int, *args: Any) -> None:
        if g == dead:
            os.kill(os.getpid(), signal.SIGKILL)
        notes(self, params, g, *args)

    monkeypatch.setattr(AgentSession, "_verify_notes", die)


@pytest.mark.parametrize("dead", [0, 1])
def test_verify_mismatch_outranks_an_agent_that_died(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead: int
) -> None:
    """Of 2 forked agents one dies before it answers verify and the other's
    workspace holds a changed file, in either agent order: the run fails with
    `verify_mismatch` naming the file, followed by the death."""
    bad = 1 - dead
    kill_in_verify(monkeypatch, dead)
    before_verify(
        monkeypatch, lambda run: flip_byte_at(run / f"rank{bad}/ws/d0000/f00000000")
    )

    s = run_session(tmp_path, {"agents_per_rank": 2})

    error = s.record["error"]
    differs = re.escape(
        f"{s.run}/rank{bad}/ws/d0000/f00000000 differs from the tree with the "
        "replayed edits (blake2b)"
    )
    died = rf"agent {dead} \(pid \d+\) died with signal 9 in verify"
    assert (s.code, error["kind"]) == (4, "verify_mismatch"), error
    assert re.fullmatch(
        rf"{differs}; rank 0 also failed, rank_lost: {died}", error["message"]
    ), error


def test_agent_death_in_verify_outranks_an_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent that dies before it answers verify fails the run as a lost rank,
    ahead of another agent's `io_error`, which follows in its notes."""

    def fail_or_die(self: AgentSession, params: Any, g: int, *args: Any) -> None:
        if g == 1:
            os.kill(os.getpid(), signal.SIGKILL)
        raise ScenarioError(ErrorKind.IO_ERROR, f"planted in agent {g}")

    monkeypatch.setattr(AgentSession, "_verify_notes", fail_or_die)

    s = run_session(tmp_path, {"agents_per_rank": 2})

    error = s.record["error"]
    assert (s.code, error["kind"]) == (4, "rank_lost"), error
    assert re.fullmatch(
        r"agent 1 \(pid \d+\) died with signal 9 in verify; also failed, "
        r"io_error: planted in agent 0",
        error["message"],
    ), error


@pytest.mark.integration
def test_clean_retry_keeps_a_mismatch_beside_a_death(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planned job whose first attempt read back a changed file while another
    agent died, and whose retry passed, still fails the plan with a `verify`
    result. It forks worker processes and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    params = {**PARAMS, "agents_per_rank": 2}
    with monkeypatch.context() as m:
        kill_in_verify(m, 1)
        before_verify(m, lambda run: flip_byte_at(run / "rank0/ws/d0000/f00000000"))
        failed = run_session(tmp_path / "a", {"agents_per_rank": 2}).record
    retry = run_session(tmp_path / "b", {"agents_per_rank": 2}).record
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep a corruption that a clean retry follows",
            "targets": {"t": str(tmp_path / "a" / "target")},
            "jobs": [
                {
                    "name": "agents",
                    "scenario": "agent.session",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": params,
                }
            ],
        }
    )
    [(_, _, spec)] = expand(plan)
    records = [
        RunRecord.model_validate({**r, "job_id": spec.job_id}) for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)

    assert (failed["error"]["kind"], retry["status"]) == ("verify_mismatch", "ok")
    assert verdict.verdict == "fail"
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("verify", "fail", "verify mismatch")
    ]


def test_source_read_error_keeps_the_workspace_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source file whose verify read meets EIO and a workspace file that differs
    fail the run with `verify_mismatch` naming the workspace file, followed by the
    source's storage error."""
    digest = faults_module.read_digest_and_close

    def fail_source(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith("/src/d0000/f00000003"):
            return Fault("read", "EIO", path), None
        return digest(path)

    def arm(run: Path) -> None:
        monkeypatch.setattr(workflow, "read_digest_and_close", fail_source)
        flip_byte_at(run / "rank0/ws/d0000/f00000000")

    before_verify(monkeypatch, arm)

    s = run_session(tmp_path, {})

    differs = f"{s.run}/rank0/ws/d0000/f00000000 differs from the tree with the "
    differs += "replayed edits (blake2b)"
    source = f"verify faults: read EIO 1, first verify: read of {s.run}/src/d0000/"
    source += "f00000003 raised EIO; 20 of 21 files checked"
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{differs}; {source}",
            "rank": 0,
            "capability": None,
        },
    )


def test_source_verify_counts_each_file_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify's read of the second of the 10 source files meets EIO and its read
    of the fourth raises EMFILE. The run fails with the raise, and the EIO
    follows as the rank's note with the files of the rank's one check of files
    in verify: 2 of the 10 source files checked, the file whose read raised and
    the 6 after it counted as skipped, and agent 0's 10 workspace files and its
    notes file, which verify still judges after the raise, so 13 of 21. Without
    the skip, the total would leave those 7 out."""

    def source(path: str) -> bool:
        return "/src/" in path

    helper = "read_digest_and_close"
    reads: list[list[str]] = []

    def arm(_: Path) -> None:
        fail_on_call(monkeypatch, workflow, helper, 2, "fault", source)
        reads.append(fail_on_call(monkeypatch, workflow, helper, 4, "EMFILE", source))

    before_verify(monkeypatch, arm)

    s = run_session(tmp_path, {})

    tree = f"{s.run}/src/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {tree}/f00000003 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{tree}/f00000001 raised EIO; 13 of 21 files checked"
        ),
    )
    assert reads == [[f"{tree}/f{i:08d}" for i in range(4)]]


def test_workspace_verify_counts_each_file_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify's read of the second of agent 0's 10 workspace files meets EIO and
    its read of the fourth raises EMFILE. The run fails with the raise, and the
    EIO follows as the rank's note: the 10 source files and 2 workspace files
    checked, of 21, since the file whose read raised, the 6 after it, and the
    notes file count as skipped."""

    def workspace(path: str) -> bool:
        return "/ws/" in path

    helper = "read_digest_and_close"
    reads: list[list[str]] = []

    def arm(_: Path) -> None:
        fail_on_call(monkeypatch, agent, helper, 2, "fault", workspace)
        reads.append(fail_on_call(monkeypatch, agent, helper, 4, "EMFILE", workspace))

    before_verify(monkeypatch, arm)

    s = run_session(tmp_path, {})

    tree = f"{s.run}/rank0/ws/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {tree}/f00000003 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{tree}/f00000001 raised EIO; 12 of 21 files checked"
        ),
    )
    assert reads == [[f"{tree}/f{i:08d}" for i in range(4)]]


def test_verify_keeps_a_judgment_bug_ahead_of_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the `append` probe, verify's judgment of the probe files raises a
    bug, kind `internal`, and its read of the second source file, which verify
    still judges after the bug, runs out of descriptors. The run fails with the
    bug, exit 70, and the raise follows it."""

    def bug(*_: Any) -> None:
        raise PrismError(ErrorKind.INTERNAL, "planted bug in the probe file judgment")

    monkeypatch.setattr(AgentSession, "_verify_probe_files", bug)
    reads: list[list[str]] = []
    before_verify(
        monkeypatch,
        lambda _: reads.append(
            fail_on_call(
                monkeypatch,
                workflow,
                "read_digest_and_close",
                2,
                "EMFILE",
                lambda p: "/src/" in p,
            )
        ),
    )

    s = run_session(tmp_path, {"probes": ["append"]})

    tree = f"{s.run}/src/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        70,
        "internal",
        (
            "planted bug in the probe file judgment; also failed, scenario_error: "
            f"open of {tree}/f00000001 {EMFILE_WORDS}"
        ),
    )
    assert reads == [[f"{tree}/f00000000", f"{tree}/f00000001"]]


def test_a_forked_agent_keeps_its_judgment_bug_ahead_of_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of 2 forked agents judges that cleanup removed its workspace, which
    raises a bug, kind `internal`, and then reads its notes, which runs out of
    descriptors. The run fails with agent 0's bug, exit 70, followed by its
    raise and then by agent 1's bug and raise."""

    def bug(self: AgentSession, g: int, check: Any) -> None:
        raise PrismError(ErrorKind.INTERNAL, f"planted bug in agent {g}")

    def notes(self: AgentSession, params: Any, g: int, *_: Any) -> None:
        later_error("EMFILE", f"notes-{g}")

    monkeypatch.setattr(AgentSession, "_verify_removed", bug)
    monkeypatch.setattr(AgentSession, "_verify_notes", notes)

    s = run_session(tmp_path, {"agents_per_rank": 2, "cleanup": True})

    agents = [
        f"planted bug in agent {g}; also failed, scenario_error: open of notes-{g} "
        f"{EMFILE_WORDS}"
        for g in range(2)
    ]
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        70,
        "internal",
        f"{agents[0]}; also failed, internal: {agents[1]}",
    )


def test_verify_judges_the_source_after_a_probe_file_read_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the `append` probe, verify's read of agent 0's probe file runs out
    of descriptors, and its read of the second of agent 0's 10 workspace files
    meets EIO. The run fails with the raise, and the EIO follows with the files
    of the rank's one check of files in verify: the probe file counts as
    skipped, and the 10 source files, which verify still judges after the raise,
    9 workspace files, and the notes file count as checked, so 20 of 22."""
    probe = fail_on_call(
        monkeypatch, agent, "read_whole_and_close", 1, "EMFILE", lambda p: ".p-" in p
    )

    def arm(_: Path) -> None:
        fail_on_call(
            monkeypatch,
            agent,
            "read_digest_and_close",
            2,
            "fault",
            lambda p: "/ws/" in p,
        )

    before_verify(monkeypatch, arm)

    s = run_session(tmp_path, {"probes": ["append"]})

    ws = f"{s.run}/rank0/ws/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {probe[0]} {EMFILE_WORDS}; rank 0 also failed, scenario_error: "
            f"verify faults: read EIO 1, first verify: read of {ws}/f00000001 raised "
            "EIO; 20 of 22 files checked"
        ),
    )


def test_verify_counts_a_workspace_whose_first_read_raised_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the `append` probe, verify's read of agent 0's probe file meets EIO,
    and its read of the first of agent 0's 10 workspace files runs out of
    descriptors. The run fails with the raise, and the EIO follows with the files
    of the rank's one check of files in verify: the probe file unread, the 10
    source files checked, and the 10 workspace files and the notes file skipped,
    so 10 of 22. Without the plan of the workspace's reads, the total would
    leave those 11 out, as 10 of 11."""
    probe = fail_on_call(
        monkeypatch, agent, "read_whole_and_close", 1, "fault", lambda p: ".p-" in p
    )
    reads: list[list[str]] = []
    before_verify(
        monkeypatch,
        lambda _: reads.append(
            fail_on_call(
                monkeypatch,
                agent,
                "read_digest_and_close",
                1,
                "EMFILE",
                lambda p: "/ws/" in p,
            )
        ),
    )

    s = run_session(tmp_path, {"probes": ["append"]})

    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {s.run}/rank0/ws/d0000/f00000000 {EMFILE_WORDS}; rank 0 also "
            f"failed, scenario_error: verify faults: read EIO 1, first verify: read "
            f"of {probe[0]} raised EIO; 10 of 22 files checked"
        ),
    )
    assert reads == [[f"{s.run}/rank0/ws/d0000/f00000000"]]


def test_episode_verify_counts_each_workspace_file_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `cleanup`, the check of agent 0's workspace after steady meets EIO on
    the second of its 10 files and runs out of descriptors on the fourth. The
    run fails with the raise, and the EIO follows as a storage error of steady:
    2 of the 10 files checked, the file whose read raised and the 6 after it
    counted as skipped. Without the plan of the workspace's reads, the total
    would leave those 7 out, as 2 of 3."""

    def workspace(path: str) -> bool:
        return "/ws/" in path

    helper = "read_digest_and_close"
    reads: list[list[str]] = []

    def arm(_: Path) -> None:
        fail_on_call(monkeypatch, agent, helper, 2, "fault", workspace)
        reads.append(fail_on_call(monkeypatch, agent, helper, 4, "EMFILE", workspace))

    before_phase(monkeypatch, "steady", arm)

    s = run_session(tmp_path, {"cleanup": True})

    ws = f"{s.run}/rank0/ws/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {ws}/f00000003 {EMFILE_WORDS}; rank 0 also failed, io_error: "
            f"steady faults: read EIO 1, first steady: read of {ws}/f00000001 raised "
            "EIO; 2 of 10 files checked"
        ),
    )
    assert reads == [[f"{ws}/f{i:08d}" for i in range(4)]]


def test_episode_verify_judges_each_agents_workspace_after_a_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `cleanup` with 2 agents, the check of agent 0's workspace after
    steady meets EIO on the second of its 10 files and runs out of descriptors
    on the fourth, and agent 1's workspace is still judged. The run fails with
    the raise, and the EIO follows as a storage error of steady with agent 0's
    2 files and agent 1's 10 checked, of 20."""

    def workspace(path: str) -> bool:
        return "/rank0/ws/" in path

    helper = "read_digest_and_close"

    def arm(_: Path) -> None:
        fail_on_call(monkeypatch, agent, helper, 2, "fault", workspace)
        fail_on_call(monkeypatch, agent, helper, 4, "EMFILE", workspace)

    before_phase(monkeypatch, "steady", arm)

    s = run_session(tmp_path, {"cleanup": True, "agents_per_rank": 2})

    ws = f"{s.run}/rank0/ws/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {ws}/f00000003 {EMFILE_WORDS}; rank 0 also failed, io_error: "
            f"steady faults: read EIO 1, first steady: read of {ws}/f00000001 raised "
            "EIO; 12 of 20 files checked"
        ),
    )


def test_removed_workspace_check_counts_a_raised_listing_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `cleanup`, verify's listing of agent 0's removed workspace runs out
    of descriptors, and its read of the agent's notes meets EIO. The run fails
    with the raise, and the EIO follows with the 10 source files checked, the
    notes file unread, and the workspace that the raised listing kept unjudged
    counted as skipped, 0 of 1 workspaces."""
    verifying = threading.local()
    real_verify = AgentSession.verify

    def listed(path: str) -> Any:
        if getattr(verifying, "on", False) and path.endswith("/rank0/ws"):
            later_error("EMFILE", path)
        return listed_names(path)

    def verify(self: AgentSession, ctx: RunContext, params: Any) -> None:
        verifying.on = True
        try:
            real_verify(self, ctx, params)
        finally:
            verifying.on = False

    monkeypatch.setattr(agent, "listed_names", listed)
    monkeypatch.setattr(AgentSession, "verify", verify)
    notes = fail_on_call(
        monkeypatch, agent, "read_whole_and_close", 1, "fault", lambda p: "note" in p
    )

    s = run_session(tmp_path, {"cleanup": True})

    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {s.run}/rank0/ws {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{notes[0]} raised EIO; 10 of 11 files, 0 of 1 workspaces checked"
        ),
    )


@needs_git
def test_object_verify_counts_each_object_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `git_worktree`, verify's read of the second of the 13 git objects
    that setup wrote meets EIO and its read of the fourth runs out of
    descriptors. The run fails with the raise, and the EIO follows with 2
    objects checked, the object whose read raised and the 9 after it counted as
    skipped, and agent 0's 10 workspace files and notes file checked, so 13 of
    24. Without the plan of the object reads, the total would leave those 10
    out, as 13 of 14."""

    def objects(path: str) -> bool:
        return "/objects/" in path

    helper = "read_digest_and_close"
    reads: list[list[str]] = []

    def arm(_: Path) -> None:
        fail_on_call(monkeypatch, agent, helper, 2, "fault", objects)
        reads.append(fail_on_call(monkeypatch, agent, helper, 4, "EMFILE", objects))

    before_verify(monkeypatch, arm)

    s = run_session(tmp_path, GIT)

    [read] = reads
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {read[3]} {EMFILE_WORDS}; rank 0 also failed, scenario_error: "
            f"verify faults: read EIO 1, first verify: read of {read[1]} raised EIO; "
            "13 of 24 files checked"
        ),
    )


@pytest.mark.integration
@needs_git
def test_commit_count_that_raises_counts_its_branch_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `commit=true`, verify's `git rev-list` fails, and its read of the
    second of agent 0's workspace files meets EIO. The run fails with git's
    error, and the EIO follows with the branch that the failed count kept
    unjudged counted as skipped, 0 of 1 branches. Without the plan of the count,
    the branch would leave the total, as 0 of 0 branches. It starts git children and
    took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "rev-list" in args:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, "git rev-list exited 128: planted"
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(agent, "run_git", run_git)

    def arm(_: Path) -> None:
        fail_on_call(
            monkeypatch,
            agent,
            "read_digest_and_close",
            2,
            "fault",
            lambda p: "/ws/" in p,
        )

    before_verify(monkeypatch, arm)

    s = run_session(tmp_path, {**GIT, "commit": True})

    ws = f"{s.run}/rank0/ws/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            "git rev-list exited 128: planted; rank 0 also failed, scenario_error: "
            f"verify faults: read EIO 1, first verify: read of {ws}/f00000001 raised "
            "EIO; 23 of 24 files, 0 of 1 branches checked"
        ),
    )


def test_shared_tree_check_counts_each_file_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree`, rank 0's read of the second of the 10 shared files
    meets EIO and its read of the fourth runs out of descriptors. The run fails
    with the raise, and the EIO follows with 2 of the 10 shared files checked,
    the file whose read raised and the 6 after it counted as skipped, beside the
    agent's notes file. Without the plan of the shared reads, the total would
    leave those 7 out, as 2 of 3 shared files."""

    def shared(path: str) -> bool:
        return "/shared/ws/" in path

    helper = "_read_shared_file"
    fail_on_call(monkeypatch, agent, helper, 2, "fault", shared)
    read = fail_on_call(monkeypatch, agent, helper, 4, "EMFILE", shared)

    s = run_session(tmp_path, {"share": "tree"})

    ws = f"{s.run}/shared/ws/d0000"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {ws}/f00000003 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{ws}/f00000001 raised EIO; 1 of 1 files, 2 of 10 shared files checked"
        ),
    )
    assert read == [f"{ws}/f{i:08d}" for i in range(4)]


def test_shared_append_check_counts_the_records_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` with 3 ops of the `append` probe, rank 0's read of the
    shared append file runs out of descriptors, and its read of the agent's
    notes meets EIO. The run fails with the raise, and the EIO follows with the
    10 shared files checked, the notes file unread, and the 3 records that the
    append file was sent counted as skipped. Without the plan of the append
    reads, those records would leave the total, as 0 of 0 records."""
    appends = fail_on_call(
        monkeypatch,
        agent,
        "read_whole_and_close",
        1,
        "EMFILE",
        lambda p: p.endswith("/.p-append"),
    )
    notes = fail_on_call(
        monkeypatch, agent, "read_whole_and_close", 1, "fault", lambda p: "note" in p
    )

    s = run_session(tmp_path, {"share": "tree", "probes": ["append"], "probe_ops": 3})

    assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {appends[0]} {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{notes[0]} raised EIO; 0 of 1 files, 10 of 10 shared files, 0 of 3 "
            "records checked"
        ),
    )


@pytest.mark.integration
@needs_git
def test_commit_check_error_keeps_the_workspace_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `commit=true` a `git rev-list` that fails in verify and a workspace
    file that differs fail the run with `verify_mismatch` naming the file,
    followed by git's error. It starts git children and took 1.5 s or more in each of
    two local 2-CPU runs, so it runs with the integration tests."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "rev-list" in args:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, "git rev-list exited 128: planted"
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(agent, "run_git", run_git)
    before_verify(
        monkeypatch, lambda run: flip_byte_at(run / "rank0/ws/d0000/f00000000")
    )

    s = run_session(tmp_path, {**GIT, "commit": True})

    differs = f"{s.run}/rank0/ws/d0000/f00000000 differs from the tree with the "
    differs += "replayed edits (blake2b)"
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{differs}; rank 0 also failed, scenario_error: git "
            "rev-list exited 128: planted",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("case", ["note", "alone", "healthy"])
def test_shared_note_mismatch_outranks_a_failed_shared_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Under `share=tree` on one rank, a rewritten note fails the run with the
    agent's `verify_mismatch` even when rank 0's judging of the shared checks
    raises, whose words follow it, the judging alone fails the run with
    `scenario_error` and its own words, and the run passes with nothing planted."""
    if case != "healthy":

        def broken(*args: Any) -> Any:
            raise RuntimeError("planted _check_shared")

        monkeypatch.setattr(AgentSession, "_check_shared", broken)
    if case == "note":
        before_verify(monkeypatch, rewrite_note)

    s = run_session(tmp_path, {"share": "tree"})

    if case == "healthy":
        assert (s.code, s.record["status"], s.checks()) == (
            0,
            "ok",
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 0]],
        )
        return
    kind, message = "scenario_error", "planted _check_shared"
    if case == "note":
        kind = "verify_mismatch"
        message = (
            f"{s.run}/notes/r00000.log has another note than step 0 wrote; rank 0 "
            "also failed, scenario_error: planted _check_shared"
        )
    assert (s.code, s.record["error"]) == (
        4,
        {"kind": kind, "message": message, "rank": 0, "capability": None},
    )


def test_verify_faults_add_over_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage error of one agent's verify read leaves the rest checked, and the
    run counts the errors of every agent, naming the lowest agent's first: each
    of 3 agents checks 10 tree files and its notes, beside the 10 files of the
    source. The plant fails only reads in the agents' own processes, since the
    rank's process reads every workspace whole after startup."""
    digest = agent._digest
    rank_pid = os.getpid()

    def fail_reads(path: str) -> tuple[str | None | Fault, Fault | None]:
        if (
            os.getpid() != rank_pid
            and path.endswith("/ws/d0000/f00000003")
            and "/rank0/" not in path
        ):
            return Fault("read", "EIO", path), None
        return digest(path)

    monkeypatch.setattr(agent, "_digest", fail_reads)

    s = run_session(tmp_path, {"agents_per_rank": 3})

    error = s.record["error"]
    faults = f"verify faults: read EIO 2, first verify: read of {s.run}/rank1/ws/"
    faults += "d0000/f00000003 raised EIO; 41 of 43 files checked"
    assert (s.code, error["kind"], error["message"]) == (4, "scenario_error", faults)


@pytest.mark.parametrize(("agents", "cpus", "window"), [(1, 4, 1), (3, 2, 2)])
def test_verify_raw(
    agents: int,
    cpus: int,
    window: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each rank keeps a verify raw file: `window`, the most agents that verify at
    once, the agents or the allowed CPUs, whichever are fewer, and 1 for one agent,
    which verifies in the rank, each agent's verify time and set size, and the
    rank's own verify time and set size."""
    monkeypatch.setattr(cpu, "allowed_cpus", lambda: set(range(cpus)))

    s = run_session(tmp_path, {"agents_per_rank": agents})

    assert s.code == 0, s.record["error"]
    doc = s.raw("verify")
    assert sorted(doc) == ["agent_pss_kib", "agent_verify_ns", "coordinator", "window"]
    assert doc["window"] == window
    assert sorted(doc["coordinator"]) == ["pss_kib", "verify_ns"]
    times = [*doc["agent_verify_ns"], doc["coordinator"]["verify_ns"]]
    kib = [*doc["agent_pss_kib"], doc["coordinator"]["pss_kib"]]
    assert len(times) == len(kib) == agents + 1
    assert all(type(n) is int and n > 0 for n in times + kib), (times, kib)
    assert doc["coordinator"]["verify_ns"] >= max(doc["agent_verify_ns"])


def test_rank_waits_for_its_agents_without_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank waits for its agents with blocking reads and never asks the hub, so
    agents that answer after a hub check, made every 0.1 s here, not every 1 s,
    still end the phase although every hub check would report a lost rank."""
    start = AgentSession._start

    def slow_start(self: AgentSession, *args: Any) -> list[int] | None:
        time.sleep(0.15)
        return start(self, *args)

    def lost(self: LocalComm) -> None:
        raise RankLost(1)

    readable = workers._readable

    def tenth(sock: Any, timeout_s: float | None) -> bool:
        return readable(sock, None if timeout_s is None else timeout_s / 10)

    monkeypatch.setattr(AgentSession, "_start", slow_start)
    monkeypatch.setattr(workers, "_readable", tenth)
    params = AgentSessionParams.model_validate(PARAMS | {"agents_per_rank": 2})
    scenario, ctx = set_up(tmp_path, params)
    monkeypatch.setattr(LocalComm, "check_alive", lost)
    try:
        done = run_phase(scenario, ctx, params, "startup")
    finally:
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)

    assert done.ops == 2


@pytest.mark.integration
@pytest.mark.parametrize(
    ("attr", "extra", "checks", "tail"),
    [
        pytest.param(
            "_read_shared_file",
            {},
            [("atomic_replace", {"read EIO": 1}), ("no_estale", {})],
            "1 of 1 files, 9 of 10 shared files checked",
            id="trees",
        ),
        pytest.param(
            "read_whole_and_close",
            PROBES,
            [
                ("atomic_replace", {}),
                ("no_estale", {}),
                ("append_atomic", {"read EIO": 1}),
            ],
            "1 of 1 files, 10 of 10 shared files, 0 of 2 records checked",
            id="appends",
        ),
    ],
)
def test_rank0_shared_read_fault_keeps_the_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    extra: dict[str, Any],
    checks: list[tuple[str, dict[str, int]]],
    tail: str,
) -> None:
    """Under `share=tree` only rank 0 reads the shared files in verify. A read
    that gets EIO leaves that file out of the checks, which rank 0 still records,
    and then both ranks end with an error that names the fault, one storage
    error, and counts what verify's checks judged, of what they judged and what
    the fault left unread, the tree file or the 2 records sent to the shared
    append file, beside rank 0's notes file, one of the files, and the other
    tree files, shared files, which a check of their own counts. Each case runs
    agent.session on thread ranks and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    real = getattr(agent, attr)
    faulted: list[str] = []

    def eio(path: str) -> Any:
        # Each agent's own notes are read the same way, before the checks.
        if not faulted and "/notes/" not in path:
            faulted.append(path)
            return Fault("read", "EIO", path), None
        return real(path)

    monkeypatch.setattr(agent, attr, eio)
    params = {**PARAMS, **extra, "share": "tree", "keep": False}
    codes, record = run_ranks("agent.session", tmp_path, params, 2, monkeypatch)
    assert (codes, record["status"], record["error"]) == (
        [4, 4],
        "failed",
        {
            "kind": "scenario_error",
            "message": (
                f"verify faults: read EIO 1, first verify: read of {faulted[0]} "
                f"raised EIO; {tail}"
            ),
            "rank": 0,
            "capability": None,
        },
    )
    assert [(s["property"], s["faults"]) for s in record["semantics"]] == checks
    assert os.listdir(tmp_path) == ["out"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fs_types", "promised"),
    [
        pytest.param(("ext4", "ext4"), [True, True], id="both-local"),
        pytest.param(("ext4", "lustre"), [True, False], id="rank1-lustre"),
        pytest.param(("lustre", "ext4"), [True, False], id="rank0-lustre"),
        pytest.param(("lustre", "nfs4"), [False, False], id="rank1-nfs"),
    ],
)
def test_shared_checks_promise_what_every_rank_mount_does(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_types: tuple[str, str],
    promised: list[bool],
) -> None:
    """The runner reads `fs_types[r]` as the mount of rank r's target, which
    holds the shared tree. Lustre promises `atomic_replace` and not
    `no_estale`, so `no_estale` is promised only when neither rank's mount is
    Lustre, and an NFS mount on any rank takes `atomic_replace` away. Each case runs
    agent.session on thread ranks and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    rank_mounts(monkeypatch, *((fs_type, {}) for fs_type in fs_types))
    params = {**PARAMS, "share": "tree", "keep": False}
    codes, record = run_ranks("agent.session", tmp_path, params, 2, monkeypatch)
    got = [(c["property"], c["promised"]) for c in record["semantics"]]
    assert (codes, got) == (
        [0, 0],
        list(zip(["atomic_replace", "no_estale"], promised, strict=True)),
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fault", "violations"),
    [
        (duplicate_append, 1),
        (drop_append, 1),
        (triple_append, 4),
        (stray_append, 1),
        (stray_chunk, 1),
    ],
)
def test_append_record_count(
    fault: Callable[[Path], None],
    violations: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both agents append two records to the one `.p-append` of `d0000`, so a
    second copy of the first, or a missing last, is one violation of the 4 records
    sent. A file holding every record three times breaks each of the 4, not 8,
    and 300 zero bytes after the 4 records whole, a chunk of no record and a
    size that is not a multiple of `note_size`, count one, as do 256 zero bytes,
    a chunk of no record in a size that is a multiple. Each case runs a whole
    agent.session job of two forked agents. Its `duplicate_append-1` case took over 2
    s on CI and the others took 1.5 s or more in each of two local 2-CPU runs, so it
    runs with the integration tests."""
    before_verify(monkeypatch, fault)
    extra = {**PROBES, "agents_per_rank": 2, "share": "tree", "probe_ops": 2}

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]["kind"], s.checks()[-1]) == (
        4,
        "verify_mismatch",
        ["append_atomic", True, 4, violations],
    )


def _cut_append_reads(
    monkeypatch: pytest.MonkeyPatch, held: int | None, err: str = "EIO"
) -> None:
    """Make rank 0's verify read of each `.p-append` get the first `held` bytes of
    the file, or every byte for None, and then fail with `err`, as a read cut
    short."""
    real = faults_module.read_whole_and_close

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(path)
        if not str(path).endswith("/.p-append") or not isinstance(got, bytes):
            return got, shut
        cut = faults_module.CutRead("read", err, str(path))
        cut.held = got[:held]
        return cut, shut

    monkeypatch.setattr(agent, "read_whole_and_close", read)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fault", "held", "check", "kind", "lead", "unjudged"),
    [
        pytest.param(
            duplicate_append,
            None,
            ["append_atomic", True, 4, 1],
            "verify_mismatch",
            "append_atomic violated 1 of 4, first {path}; ",
            {},
            id="duplicate",
        ),
        pytest.param(
            triple_append,
            None,
            ["append_atomic", True, 4, 4],
            "verify_mismatch",
            "append_atomic violated 4 of 4, first {path}; ",
            {},
            id="triple",
        ),
        pytest.param(
            stray_append,
            None,
            ["append_atomic", True, 4, 1],
            "verify_mismatch",
            "append_atomic violated 1 of 4, first {path}; ",
            {},
            id="stray",
        ),
        pytest.param(
            stray_first,
            None,
            ["append_atomic", True, 4, 1],
            "verify_mismatch",
            "append_atomic violated 1 of 4, first {path}; ",
            {},
            id="stray-first",
        ),
        pytest.param(
            None,
            None,
            ["append_atomic", True, 0, 0],
            "scenario_error",
            "",
            {"read EIO": 1},
            id="whole",
        ),
        # The 4 records of 256 bytes hold 1024, so 1000 bytes end 232 bytes into
        # the 4th.
        pytest.param(
            None,
            1000,
            ["append_atomic", True, 0, 0],
            "scenario_error",
            "",
            {"read EIO": 1},
            id="inside-a-record",
        ),
    ],
)
def test_append_cut_read_counts_what_it_got(
    fault: Callable[[Path], None] | None,
    held: int | None,
    check: list[object],
    kind: str,
    lead: str,
    unjudged: dict[str, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The read of the one `.p-append` gets the whole file, or its first 1000
    bytes, and then fails with EIO. A second copy of the first record among the
    bytes it got is 1 violation of the 4 records sent, every record held three
    times is 4 of 4, and 300 zero bytes after the 4 records, or 256 before them,
    a whole chunk of no record among the bytes it got, are 1 of 4, so violations
    stay within `checked`, followed by the EIO, one storage error.
    The 4 records whole prove nothing, and neither do the first 3 whole and the
    part of the 4th that the cut read got, since the rest of the file is unread,
    so the file's records leave `checked` as unread and the EIO, still one
    storage error, fails the run alone, the one fault that left the check's
    events unjudged. The words also count what verify judged in its other
    units, the 2 agents' notes files and the 10 shared files of the tree. Each case
    forks worker processes and took 1.5 s or more in each of two local 2-CPU runs, so
    it runs with the integration tests."""
    if fault is not None:
        before_verify(monkeypatch, fault)
    _cut_append_reads(monkeypatch, held)
    extra = {**PROBES, "agents_per_rank": 2, "share": "tree", "probe_ops": 2}

    s = run_session(tmp_path, extra)

    path = f"{s.run}/shared/ws/d0000/.p-append"
    checked = check[2]
    faults = (
        f"verify faults: read EIO 1, first verify: read of {path} raised EIO; "
        f"2 of 2 files, 10 of 10 shared files, {checked} of 4 records checked"
    )
    appends = s.record["semantics"][-1]
    assert (s.code, s.record["error"], s.checks()[-1], appends["faults"]) == (
        4,
        {
            "kind": kind,
            "message": lead.format(path=path) + faults,
            "rank": 0,
            "capability": None,
        },
        check,
        unjudged,
    )


def test_append_verify_does_not_count_unread_records_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ENOENT of the read of an open shared append file leaves its records
    unread, an `append_atomic` fault with no violation, and the run fails with
    `scenario_error`."""
    _cut_append_reads(monkeypatch, 0, "ENOENT")
    s = run_session(tmp_path, {**PROBES, "share": "tree", "probe_ops": 2})
    check = next(
        row for row in s.record["semantics"] if row["property"] == "append_atomic"
    )
    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    assert (check["violations"], check["faults"]) == (0, {"read ENOENT": 1})


Plant = Callable[[Path, pytest.MonkeyPatch], None]


def cut_notes(flip: bool, err: str = "EIO") -> Plant:
    """Return a plant that flips the first byte of agent 0's notes when `flip`, and
    makes verify's read of them fail with `err` after their first 100 bytes."""

    def plant(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        notes = run / "notes" / "r00000.log"
        if flip:
            flip_byte_at(notes)
        real = faults_module.read_whole_and_close

        def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
            got, shut = real(path)
            if str(path) != str(notes) or not isinstance(got, bytes):
                return got, shut
            cut = faults_module.CutRead("read", err, str(path))
            cut.held = got[:100]
            return cut, shut

        monkeypatch.setattr(agent, "read_whole_and_close", read)

    return plant


def gone(name: str) -> Plant:
    """Return a plant that removes the file `name` of the run directory."""
    return lambda run, monkeypatch: os.unlink(run / name)


def failed_listing(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each listing of a directory named `ws` by `listed_names` fail with EIO
    before it returns an entry."""
    fail_scan(monkeypatch, "ws", ("listed_names",))


def stale_listing(lead: list[str]) -> Plant:
    """Return a plant that leaves agent 0's workspace after cleanup holding the
    directories `lead`, and makes each listing of it return them and then fail
    with ESTALE."""

    def plant(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        ws = run / "rank0" / "ws"
        ws.mkdir()
        for name in lead:
            (ws / name).mkdir()
        cut_scan(monkeypatch, lambda p: p == str(ws), lead, errno.ESTALE)

    return plant


def close_eio(helper: str, name: str) -> Plant:
    """Return a plant that makes the close after the read of the file `name` of the
    run directory by the `agent` module's `helper` fail with EIO."""

    def plant(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        real = getattr(agent, helper)
        faulted = str(run / name)

        def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
            got, shut = real(path)
            return (
                (got, Fault("close", "EIO", faulted))
                if path == faulted
                else (got, shut)
            )

        monkeypatch.setattr(agent, helper, read)

    return plant


def open_fault(helper: str, name: str) -> Plant:
    """Return a plant that makes the read of the file `name` of the run directory by
    the `agent` module's `helper` give the `Fault` of an `open` that met EIO."""

    def plant(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        real = getattr(agent, helper)
        faulted = str(run / name)

        def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
            return (
                (Fault("open", "EIO", faulted), None) if path == faulted else real(path)
            )

        monkeypatch.setattr(agent, helper, read)

    return plant


SHARED_APPENDS = {**PROBES, "agents_per_rank": 2, "share": "tree", "probe_ops": 2}


@pytest.mark.parametrize(
    ("extra", "plant", "kind", "message", "checks"),
    [
        pytest.param(
            {},
            cut_notes(flip=False),
            "scenario_error",
            "verify faults: read EIO 1, first verify: read of "
            "{run}/notes/r00000.log raised EIO; 20 of 21 files checked",
            [],
            id="cut-notes",
        ),
        pytest.param(
            {},
            cut_notes(flip=True),
            "verify_mismatch",
            "{run}/notes/r00000.log has another note before read of "
            "{run}/notes/r00000.log raised EIO; verify faults: read EIO 1, first "
            "verify: read of {run}/notes/r00000.log raised EIO; 21 of 21 files "
            "checked",
            [],
            id="cut-notes-flipped",
        ),
        pytest.param(
            {},
            cut_notes(flip=False, err="ESTALE"),
            "scenario_error",
            "verify faults: read ESTALE 1, first verify: read of "
            "{run}/notes/r00000.log raised ESTALE; 20 of 21 files checked",
            [],
            id="cut-notes-estale",
        ),
        pytest.param(
            {},
            gone("notes/r00000.log"),
            "verify_mismatch",
            "{run}/notes/r00000.log is missing, not 3 notes of 256",
            [],
            id="missing-notes",
        ),
        pytest.param(
            {},
            gone("rank0/ws/d0000/f00000000"),
            "verify_mismatch",
            "{run}/rank0/ws/d0000/f00000000 is missing, the tree manifest lists it",
            [],
            id="missing-workspace",
        ),
        pytest.param(
            {"share": "dir"},
            gone("shared/ws/d0000/a00000-f00000000"),
            "verify_mismatch",
            "{run}/shared/ws/d0000/a00000-f00000000 is missing, the tree manifest "
            "lists it",
            [],
            id="missing-dir-workspace",
        ),
        pytest.param(
            {"cleanup": True},
            failed_listing,
            "scenario_error",
            "verify faults: listdir EIO 1, first verify: listdir of {run}/rank0/ws "
            "raised EIO; 11 of 11 files, 0 of 1 workspaces checked",
            [],
            id="cleanup-listing",
        ),
        pytest.param(
            {"cleanup": True},
            stale_listing([]),
            "scenario_error",
            "verify faults: listdir ESTALE 1, first verify: listdir of {run}/rank0/ws "
            "raised ESTALE; 11 of 11 files, 0 of 1 workspaces checked",
            [],
            id="cleanup-listing-estale",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            {"cleanup": True},
            stale_listing(["d0000"]),
            "verify_mismatch",
            "{run}/rank0/ws is left after cleanup, holding d0000; verify faults: "
            "listdir ESTALE 1, first verify: listdir of {run}/rank0/ws raised "
            "ESTALE; 11 of 11 files, 1 of 1 workspaces checked",
            [],
            id="cleanup-cut-listing-estale",
        ),
        pytest.param(
            {"cleanup": True},
            lambda run, _: (run / "rank0" / "ws").mkdir(),
            "verify_mismatch",
            "{run}/rank0/ws is left after cleanup, holding no entry",
            [],
            id="cleanup-empty",
        ),
        pytest.param(
            SHARED_APPENDS,
            gone("shared/ws/d0000/.p-append"),
            "verify_mismatch",
            "append_atomic violated 4 of 4, first {run}/shared/ws/d0000/.p-append",
            [
                ["atomic_replace", True, 82, 0],
                ["no_estale", True, 72, 0],
                ["append_atomic", True, 4, 4],
            ],
            id="missing-append",
        ),
        pytest.param(
            SHARED_APPENDS,
            lambda run, monkeypatch: _cut_append_reads(monkeypatch, None, "ESTALE"),
            "scenario_error",
            "verify faults: read ESTALE 1, first verify: read of "
            "{run}/shared/ws/d0000/.p-append raised ESTALE; 2 of 2 files, 10 of 10 "
            "shared files, 0 of 4 records checked",
            [
                ["atomic_replace", True, 82, 0],
                ["no_estale", True, 72, 0],
                ["append_atomic", True, 0, 0],
            ],
            id="cut-appends-estale",
        ),
        pytest.param(
            {"share": "tree"},
            gone("shared/ws/d0000/f00000004"),
            "verify_mismatch",
            "atomic_replace violated 1 of 46, first {run}/shared/ws/d0000/f00000004",
            [["atomic_replace", True, 46, 1], ["no_estale", True, 36, 0]],
            id="missing-shared",
        ),
        pytest.param(
            {"probes": ["append"], "probe_ops": 2},
            close_eio("read_whole_and_close", "rank0/ws/d0000/.p-append-a00000"),
            "scenario_error",
            "verify faults: close EIO 1, first verify: close of "
            "{run}/rank0/ws/d0000/.p-append-a00000 raised EIO; 22 of 22 files "
            "checked",
            [],
            id="close-probe",
        ),
        pytest.param(
            {"share": "tree"},
            close_eio("_read_shared_file", "shared/ws/d0000/f00000004"),
            "scenario_error",
            "verify faults: close EIO 1, first verify: close of "
            "{run}/shared/ws/d0000/f00000004 raised EIO; 1 of 1 files, 10 of 10 "
            "shared files checked",
            [["atomic_replace", True, 46, 0], ["no_estale", True, 36, 0]],
            id="close-shared",
        ),
        pytest.param(
            SHARED_APPENDS,
            close_eio("read_whole_and_close", "shared/ws/d0000/.p-append"),
            "scenario_error",
            "verify faults: close EIO 1, first verify: close of "
            "{run}/shared/ws/d0000/.p-append raised EIO; 2 of 2 files, 10 of 10 "
            "shared files, 4 of 4 records checked",
            [
                ["atomic_replace", True, 82, 0],
                ["no_estale", True, 72, 0],
                ["append_atomic", True, 4, 0],
            ],
            id="close-appends",
        ),
        pytest.param(
            {},
            close_eio("read_whole_and_close", "notes/r00000.log"),
            "scenario_error",
            "verify faults: close EIO 1, first verify: close of "
            "{run}/notes/r00000.log raised EIO; 21 of 21 files checked",
            [],
            id="close-notes",
        ),
        pytest.param(
            {},
            open_fault("read_digest_and_close", "rank0/ws/d0000/f00000000"),
            "scenario_error",
            "verify faults: open EIO 1, first verify: open of "
            "{run}/rank0/ws/d0000/f00000000 raised EIO; 20 of 21 files checked",
            [],
            id="open-workspace",
        ),
        pytest.param(
            {"share": "tree"},
            open_fault("_read_shared_file", "shared/ws/d0000/f00000004"),
            "scenario_error",
            "verify faults: open EIO 1, first verify: open of "
            "{run}/shared/ws/d0000/f00000004 raised EIO; 1 of 1 files, 9 of 10 "
            "shared files checked",
            [["atomic_replace", True, 45, 0], ["no_estale", True, 36, 0]],
            id="open-shared",
        ),
        pytest.param(
            {"probes": ["append"], "probe_ops": 2},
            open_fault("read_whole_and_close", "rank0/ws/d0000/.p-append-a00000"),
            "scenario_error",
            "verify faults: open EIO 1, first verify: open of "
            "{run}/rank0/ws/d0000/.p-append-a00000 raised EIO; 21 of 22 files "
            "checked",
            [],
            id="open-probe",
        ),
        pytest.param(
            {},
            open_fault("read_whole_and_close", "notes/r00000.log"),
            "scenario_error",
            "verify faults: open EIO 1, first verify: open of "
            "{run}/notes/r00000.log raised EIO; 20 of 21 files checked",
            [],
            id="open-notes",
        ),
        pytest.param(
            SHARED_APPENDS,
            open_fault("read_whole_and_close", "shared/ws/d0000/.p-append"),
            "scenario_error",
            "verify faults: open EIO 1, first verify: open of "
            "{run}/shared/ws/d0000/.p-append raised EIO; 2 of 2 files, 10 of 10 "
            "shared files, 0 of 4 records checked",
            [
                ["atomic_replace", True, 82, 0],
                ["no_estale", True, 72, 0],
                ["append_atomic", True, 0, 0],
            ],
            id="open-appends",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_verify_judges_missing_files_cut_reads_and_failed_closes(
    extra: dict[str, Any],
    plant: Plant,
    kind: str,
    message: str,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each case plants one fault just before verify, whose words count every
    file it judged, the source's 10 under `private` included, and under `tree`
    rank 0's shared files in a unit of their own. Notes whose read
    fails after 100 bytes that start the notes the steps wrote are unread, so
    20 of 21 files are checked, and after 100 bytes that start no notes file
    are wrong data, named with the read's EIO, and still judged, so all 21 are.
    An agent's notes file, or its workspace file under `private` or `dir`, that
    is gone is wrong data. After cleanup, a listing of the workspace that fails
    with EIO before it returns an entry leaves the workspace unread, so 0 of 1
    workspaces is checked, and an empty workspace that is left is wrong data. A
    shared append file that is gone holds none of the 4 records sent to it, and a
    shared tree file that is gone holds no version, so each is a violation. A close that fails after a whole
    read of an agent's probe append file, a shared tree file, a shared append
    file, or the notes is a storage fault of verify beside the read it judged,
    so it fails the run as `scenario_error` with every file or record checked.
    An ESTALE in place of the EIO of the notes read, of a listing of the
    workspace, or of a whole read of the shared append file is a storage error
    as the EIO is, never a missing file or record: the notes, the workspace that
    listed no entry, and the file's 4 records are unread, and an entry that the
    listing returned before the ESTALE is still wrong data. So is an EIO of the
    open of a workspace file, a shared tree file, a probe append file, the
    notes, or the shared append file, which leaves the file, or the append
    file's 4 records, unread. Each case runs an agent.session job on one rank. Its
    `cleanup-listing-estale` case took over 2 s in a floor-check run on CI and its
    `open-appends` case took 1.5 s or more in each of two local 2-CPU runs, so they
    run with the integration tests."""
    before_verify(monkeypatch, lambda run: plant(run, monkeypatch))

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"], s.checks()) == (
        4,
        {
            "kind": kind,
            "message": message.format(run=s.run),
            "rank": 0,
            "capability": None,
        },
        checks,
    )


@pytest.mark.parametrize("copy", ["scratch", "target"])
def test_verify_judges_each_edit_under_scratch(
    copy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `scratch_target` the steps write their edits under the scratch root,
    and verify judges each edited file there against its replayed edit and its
    copy under the target against the manifest, so a byte flipped in either
    copy of f00000002, which step 1 edits, is wrong data named by its path."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    edited = "rank0/ws/d0000/f00000002"

    def root(run: Path) -> Path:
        return scratch / "prism-agent" / run.name if copy == "scratch" else run

    before_verify(monkeypatch, lambda run: flip_byte_at(root(run) / edited))

    s = run_session(tmp_path, {"scratch_target": str(scratch)})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{root(s.run)}/{edited} differs from the tree with the "
            "replayed edits (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("extra", "stonewall_ns"),
    [({}, 300_000_000_000), ({"duration_s": None}, None)],
    ids=["default", "fixed-work"],
)
def test_default_steady_is_time_based(
    extra: dict[str, Any], stonewall_ns: int | None
) -> None:
    """By default each agent's steady steps stop at 300 s, capped at 30,000 steps,
    which setup plans before the fork for every agent, and a null `duration_s` runs
    every step. Versions 7 and later keep these records out of the cells of
    version 6, which ran 100 steps."""
    steady = AgentSession().phases(AgentSessionParams(**extra))[1]

    assert (steady.name, steady.iterations, steady.stonewall_ns) == (
        "steady",
        30_000,
        stonewall_ns,
    )
    assert AgentSession.version == 15


@pytest.mark.parametrize(
    ("extra", "aligned"),
    [
        pytest.param(
            {**PROBES, "cleanup": True},
            {
                "startup": True,
                "steady": False,
                "op-stat": True,
                "op-create": True,
                "op-unlink": True,
                "op-read": True,
                "op-append": True,
                "op-grep": True,
                "cleanup": False,
            },
            id="probes",
        ),
        pytest.param(
            {"episodes": 2, "cleanup": True},
            {
                "startup-0": True,
                "steady-0": False,
                "cleanup-0": False,
                "startup-1": True,
                "steady-1": False,
                "cleanup-1": False,
            },
            id="episodes",
        ),
    ],
)
def test_herd_phases_start_at_one_instant(
    extra: dict[str, Any], aligned: dict[str, bool]
) -> None:
    """The startup and probe phases are herds of every agent on every rank, so each
    sets `aligned_start` and its ranks start it at one instant; version 9 and later
    keep these records out of the cells of version 8, whose ranks started each
    phase as the agreement reached them."""
    params = AgentSessionParams.model_validate({**PARAMS, "keep": False, **extra})

    phases = AgentSession().phases(params)

    assert {p.name: p.aligned_start for p in phases} == aligned


@pytest.mark.integration
def test_stonewall_before_first_step(tmp_path: Path) -> None:
    """Step 0 of agent 0 is due 576 ms into steady, after the 1 ms deadline, so the
    agent runs no step, and the run passes with a steady phase of 0 ops that lasts
    the stonewall. It runs an agent.session job on one rank and took 1.5 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""
    s = run_session(tmp_path, {"think_ms": 1000.0, "duration_s": 0.001})

    assert s.code == 0, s.record["error"]
    steady = s.record["phases"][1]
    assert (steady["ops"], steady["straggler_ratio"], steady["exhausted_ranks"]) == (
        0,
        1.0,
        0,
    )
    assert steady["wall_ns"] >= 1_000_000
    assert (s.run / "notes" / "r00000.log").read_bytes() == b""


def test_lag_summary() -> None:
    assert lag_summary([10, 0, 1000, 5]) == {"n": 4, "p50": 5, "p99": 1000, "max": 1000}
    assert lag_summary([]) == {"n": 0, "p50": 0, "p99": 0, "max": 0}


@pytest.mark.parametrize(
    ("extra", "payload_ns", "late_ns", "ops", "window_ns", "think_ns"),
    [
        pytest.param({}, 0, 0, 3, 2554475, 2554475, id="fixed"),
        pytest.param(
            {"iterations": 100, "duration_s": 0.002},
            0,
            0,
            2,
            2000000,
            2000000,
            id="stonewall",
        ),
        pytest.param({}, 1000000, 0, 3, 2554475, 2554475, id="payload-time"),
        pytest.param(
            {"think_ms": 0.0, "iterations": 100, "duration_s": 0.003},
            1000000,
            0,
            100,
            0,
            0,
            id="payload-stonewall",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            {"iterations": 100, "duration_s": 0.0005},
            0,
            0,
            0,
            500000,
            500000,
            id="first-step-overdue",
        ),
        pytest.param({}, 0, 7000, 3, 2575475, 2554475, id="late-wakeup"),
        pytest.param(
            {"iterations": 100, "duration_s": 0.002},
            0,
            50000,
            1,
            2034171,
            1934171,
            id="wakeup-after-stonewall",
        ),
        pytest.param(
            {"iterations": 100, "duration_s": 0.002034171},
            0,
            50000,
            1,
            2034171,
            1934171,
            id="wakeup-at-stonewall",
        ),
    ],
)
def test_think_schedule(
    extra: dict[str, Any],
    payload_ns: int,
    late_ns: int,
    ops: int,
    window_ns: int,
    think_ns: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its `payload-stonewall` case runs the startup and steady phases of
    agent.session and took over 2 s in a floor-check run on CI, so it runs with the
    integration tests."""
    params = AgentSessionParams.model_validate({**PARAMS, "think_ms": 1.0, **extra})
    scenario, ctx = set_up(tmp_path, params, late_ns=late_ns)
    clock = ctx.clock
    assert isinstance(clock, FakeClock)

    def slow(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            clock.advance(payload_ns)
            return real(*args)

        return call

    # Setup made the edit payloads and planned every step, so a seeded fill, plan,
    # or think draw in the window would show here.
    monkeypatch.setattr(AlignedBuffer, "fill_seeded", slow(AlignedBuffer.fill_seeded))
    monkeypatch.setattr(agent, "_plan", slow(agent._plan))
    monkeypatch.setattr(agent, "_think_gaps", slow(agent._think_gaps))
    # So would making a path or the raw doc's summaries in the window.
    monkeypatch.setattr(agent, "share_path", slow(agent.share_path))
    monkeypatch.setattr(agent, "lag_summary", slow(lag_summary))
    monkeypatch.setattr(cpu, "_cpu_doc", slow(cpu._cpu_doc))
    run_phase(scenario, ctx, params, "startup")
    done = run_phase(scenario, ctx, params, "steady")

    # Storage costs 0 fake ns, so the steady window holds only agent 0's think gaps,
    # 576456, 1357715, and 620304 ns for seed 0 (measured, Python 3.12.15). Under
    # the 2 ms stonewall step 2 is due at 2554475 ns, so the agent stops at the
    # deadline. A 1 ms fill, plan, or draw adds nothing, so without think time no
    # clock moves and the 3 ms stonewall never stops the 100 steps. Step 0 is due at
    # 576456 ns, after a 0.5 ms deadline, so the agent runs no step and waits out
    # the deadline. A sleep that wakes 7 us late makes each step 7 us late, and the
    # next gap counts from that late start. With sleeps 50 us late, step 1 is due at
    # 1984171 ns, before either stonewall, but its sleep wakes at 2034171 ns, past the
    # 2 ms stonewall and on the 2034171 ns one, so the agent ends there with 1 step.
    # The pause time holds each gap the agent slept, the deadline wait only up to
    # the stonewall, and no late wakeup: at the 2 ms stonewall the third gap is cut
    # to 65829 ns, and a gap that wakes past the stonewall counts in full.
    assert (done.ops, done.t1_ns - done.t0_ns) == (ops, window_ns)
    assert ctx.raw_docs["steady"]["agent_ops"] == [ops]
    assert ctx.raw_docs["steady"]["agent_think_ns"] == [think_ns]
    lag = ctx.raw_docs["steady"]["lag_ns"]
    assert lag == {"n": ops, "p50": late_ns, "p99": late_ns, "max": late_ns}


@pytest.mark.parametrize(
    ("extra", "gaps"),
    [
        pytest.param({}, [28822795, 67885759, 31015219], id="exponential"),
        pytest.param({"think_scale": 0.1}, [2882280, 6788576, 3101522], id="scale"),
        pytest.param({"think_max_ms": 60}, [28822795, 60000000, 31015219], id="cap"),
        pytest.param(
            {"think_scale": 0.5, "think_max_ms": 30},
            [14411398, 30000000, 15507609],
            id="scale-then-cap",
        ),
        pytest.param(
            {"think_dist": "fixed", "think_scale": 0.5}, [25000000] * 3, id="fixed"
        ),
        pytest.param(
            {"think_dist": "lognormal", "think_sigma": 0.91},
            [25160905, 19611693, 8188170],
            id="lognormal",
        ),
        pytest.param(
            {"think_dist": "lognormal", "think_sigma": 0.91, "think_scale": 0.0},
            [0, 0, 0],
            id="scale-zero",
        ),
    ],
)
def test_think_gaps(extra: dict[str, Any], gaps: list[int]) -> None:
    """Agent 0's gaps at `think_ms` 50 for seed 0 (computed). The
    exponential gaps are `random.Random(f"0:0:{s}:think").expovariate(1.0)` times
    50 ms, the lognormal ones invert `stratified_uniforms("0:0:think", 3)`. The cap
    applies after the scale, so step 1's 33.9 ms scaled gap becomes 30 ms, where a
    cap before the scale would give 15 ms."""
    params = AgentSessionParams.model_validate({**PARAMS, "think_ms": 50.0, **extra})
    assert agent._think_gaps(params, 0) == gaps


@pytest.mark.parametrize(
    ("seed", "g", "step", "think_ms", "gap"),
    [(0, 1, 0, 50.0, 38472415), (7, 3, 11, 250.0, 85850813)],
)
def test_think_default_gap_unchanged(
    seed: int, g: int, step: int, think_ms: float, gap: int
) -> None:
    """At the default `think_dist`, `think_scale`, and `think_max_ms`, each gap is
    the seeded exponential draw times `think_ms`, rounded once."""
    params = AgentSessionParams.model_validate(
        {**PARAMS, "seed": seed, "think_ms": think_ms, "iterations": 12}
    )
    draw = random.Random(f"{seed}:{g}:{step}:think").expovariate(1.0)
    assert agent._think_gaps(params, g)[step] == gap == round(draw * think_ms * 1e6)


def test_think_lognormal_mean() -> None:
    """Lognormal gaps have mean `think_ms` and median `think_ms * exp(-sigma**2 / 2)`,
    660.97 ms at 1000 ms and sigma 0.91."""
    params = AgentSessionParams.model_validate(
        {
            **PARAMS,
            "think_ms": 1000.0,
            "think_dist": "lognormal",
            "think_sigma": 0.91,
            "iterations": 20_000,
        }
    )
    gaps = agent._think_gaps(params, 0)
    assert sum(gaps) / len(gaps) == pytest.approx(1e9, rel=0.01)
    assert sorted(gaps)[10_000] == pytest.approx(660.97e6, rel=0.01)


@pytest.mark.parametrize(("u", "gap"), [(0.0, 18822), (1.0, 58026257546)])
def test_think_lognormal_end_draw(
    u: float, gap: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A uniform draw of 0.0 or 1.0 gives the gap of the nearest float inside
    (0, 1), `exp(0.91 * NormalDist().inv_cdf(p) - 0.91**2 / 2) * 50 ms` with `p`
    at `2**-53` or `1 - 2**-53`."""
    monkeypatch.setattr(agent, "stratified_uniforms", lambda _key, n: [u] * n)
    params = AgentSessionParams.model_validate(
        {**PARAMS, "think_ms": 50.0, "think_dist": "lognormal", "think_sigma": 0.91}
    )
    assert agent._think_gaps(params, 0) == [gap] * 3


@pytest.mark.parametrize(
    ("extra", "g", "steps"),
    [
        (
            {},
            0,
            [
                ([4, 7], [(5, 12), (9, 13)], "d0b172ba"),
                ([9, 0], [(5, 9), (2, 1)], "8b5beb36"),
                ([7, 8], [(9, 4), (5, 0)], "d7954170"),
            ],
        ),
        (
            {},
            1,
            [
                ([3, 6], [(5, 9), (0, 15)], "294db17a"),
                ([9, 3], [(8, 4), (2, 1)], "dc2b450e"),
                ([0, 8], [(6, 7), (4, 14)], "116a5d7d"),
            ],
        ),
        (
            {"zipf_s": 1.0},
            0,
            [
                ([0, 4], [(5, 15), (2, 5)], "ae95ea7b"),
                ([2, 3], [(1, 10), (0, 9)], "f79c29e3"),
                ([1, 5], [(1, 0), (6, 12)], "823f7083"),
            ],
        ),
        (
            {"share": "file"},
            0,
            [
                ([0, 0], [(0, 12), (0, 13)], "d0b172ba"),
                ([0, 0], [(0, 9), (0, 1)], "8b5beb36"),
                ([0, 0], [(0, 4), (0, 0)], "d7954170"),
            ],
        ),
    ],
)
def test_compact_plan_steps(
    extra: dict[str, Any], g: int, steps: list[tuple[Any, ...]]
) -> None:
    """Step s of a compact plan holds `_plan`'s 2 search picks and then its 2 edit
    picks at `picks[4 * s:]`, the edits' payload indices at `payload_ids[2 * s:]`,
    and its 256-byte note at `notes[256 * s:]`, given here by its 4-byte blake2b
    digest (computed, seed 0). `share=file` zeroes the picks after the draw, so its
    payloads and notes are those of `private`."""
    params = AgentSessionParams.model_validate({**PARAMS, **extra})
    plan = agent._compact_plan(params, g)
    picks, ids, notes = plan.picks.tolist(), plan.payload_ids.tolist(), plan.notes
    assert [
        (
            picks[4 * s : 4 * s + 2],
            list(zip(picks[4 * s + 2 : 4 * s + 4], ids[2 * s : 2 * s + 2])),
            hashlib.blake2b(notes[256 * s : 256 * (s + 1)], digest_size=4).hexdigest(),
        )
        for s in range(3)
    ] == steps
    assert (len(picks), len(ids), len(notes)) == (12, 6, 768)


@pytest.mark.parametrize(
    ("num_files", "code", "picks"),
    [
        (
            65_536,
            "H",
            [33578, 58833, 43478, 43753, 7071, 46133, 38998, 38934, 59566, 64269],
        ),
        (
            70_000,
            "I",
            [33578, 58833, 43478, 69823, 7071, 46133, 38998, 38934, 59566, 64269],
        ),
    ],
)
def test_compact_plan_wide_picks(num_files: int, code: str, picks: list[int]) -> None:
    """A pick takes 2 bytes up to 65,536 files and 4 above, where agent 0's step 0
    picks file 69,823 (computed, seed 0)."""
    params = AgentSessionParams.model_validate(
        {**PARAMS, "num_files": num_files, "total_bytes": num_files}
    )
    plan = agent._compact_plan(params, 0)
    assert (plan.picks.format, plan.picks.tolist()[:10]) == (code, picks)


@pytest.mark.parametrize(
    ("extra", "per_step"),
    [
        ({}, 302),
        ({"think_ms": 1.0}, 310),
        ({"note_size": 65_536}, 65_582),
        ({"num_files": 70_000, "total_bytes": 70_000}, 346),
    ],
)
def test_compact_plan_bytes(extra: dict[str, Any], per_step: int) -> None:
    """At the defaults a planned step takes 302 B: 2 B for each of 22 picks, 1 B for
    each of 2 payload indices, and the 256 B note. A think gap adds 8 B, and 4-byte
    picks above 65,536 files add 44 B. Each array is allocated whole, so it takes
    no more memory than its bytes and its object header, under 100 B."""
    params = AgentSessionParams.model_validate({"iterations": 100, **extra})
    plan = agent._compact_plan(params, 0)
    arrays = [plan.picks, plan.payload_ids, plan.notes]
    if plan.gaps is not None:
        arrays.append(memoryview(plan.gaps))
    assert sum(view.nbytes for view in arrays) == plan.nbytes == 100 * per_step
    spare = [sys.getsizeof(view.obj) - view.nbytes for view in arrays]
    assert max(spare) < 100, spare


@pytest.mark.parametrize(
    ("extra", "gaps"),
    [
        ({"think_ms": 5.0}, [[2882280, 6788576, 3101522], [3847241, 3405227, 1437861]]),
        (
            {"think_dist": "profile", "think_profile": "test-gaps"},
            [
                [2885633512, 2192639838, 1189549202],
                [4854410718, 10671359499, 7143053030],
            ],
        ),
    ],
)
def test_compact_plan_gaps(
    extra: dict[str, Any], gaps: list[list[int]], think_dir: Path
) -> None:
    """A compact plan holds `_think_gaps` of each agent, also under a profile, whose
    gaps are above 0 at `think_ms` 0."""
    install_gaps(think_dir, 1)
    params = AgentSessionParams.model_validate({**PARAMS, **extra})
    for g, want in enumerate(gaps):
        plan = agent._compact_plan(params, g)
        assert plan.gaps is not None
        assert plan.gaps.tolist() == want == agent._think_gaps(params, g)


def test_compact_plan_skips_think_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """At `think_ms` 0 every gap is 0, so planning draws none."""

    def boom(*args: Any) -> list[int]:
        raise AssertionError("drew think gaps at think_ms 0")

    monkeypatch.setattr(agent, "_think_gaps", boom)
    plan = agent._compact_plan(AgentSessionParams.model_validate(PARAMS), 0)
    assert plan.gaps is None


@pytest.mark.parametrize(
    ("name", "at", "message"),
    [
        ("notes", 276, "has another note than step 1 wrote"),
        ("payload_ids", 4, "/ws/d0000/f00000009 differs"),
    ],
)
def test_verify_redraws_compact_steps(
    name: str, at: int, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify draws the steps again from the seed, so a note or an edit's payload
    stored wrong in the compact plan, which the steady step writes, fails the run.
    Byte 276 lies in step 1's note, and step 2 makes the last edit of file 9, with
    payload 4."""
    compact = agent._compact_plan

    def flip(params: AgentSessionParams, g: int, agents: int) -> agent._CompactPlan:
        plan = compact(params, g, agents)
        getattr(plan, name)[at] ^= 1
        return plan

    monkeypatch.setattr(agent, "_compact_plan", flip)

    s = run_session(tmp_path, {})

    error = s.record["error"]
    assert (s.code, error["kind"]) == (4, "verify_mismatch")
    assert message in error["message"], error["message"]


def install_gaps(directory: Path, *versions: int) -> None:
    """Install the table `[[0, 1], [0.5, 4], [1, 16]]` as `test-gaps@<v>` for each
    of `versions`."""
    for v in versions:
        doc = think_doc("test-gaps", v, [(0.0, 1.0), (0.5, 4.0), (1.0, 16.0)])
        (directory / f"test-gaps@{v}.json").write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("extra", "gaps"),
    [
        ({}, [2885633512, 2192639838, 1189549202]),
        ({"think_scale": 0.1}, [288563351, 219263984, 118954920]),
        ({"think_max_ms": 2500}, [2500000000, 2192639838, 1189549202]),
    ],
)
def test_think_profile_draw(
    extra: dict[str, Any], gaps: list[int], think_dir: Path
) -> None:
    """Agent 0's gaps for seed 0 are the table's seconds at
    `stratified_uniforms("0:0:think", 3)`: step 0's u 0.38222202067162714 lies
    between the knots at p 0 and 0.5, so its gap is `4**(u / 0.5)` s,
    2.8856335115 s (computed)."""
    install_gaps(think_dir, 1)
    params = AgentSessionParams.model_validate(
        {**PARAMS, "think_dist": "profile", "think_profile": "test-gaps", **extra}
    )
    assert agent._think_gaps(params, 0) == gaps


@pytest.mark.parametrize(
    ("value", "stored"),
    [("test-gaps", "test-gaps@2"), ("test-gaps@1", "test-gaps@1")],
)
def test_think_profile_name_normalized(
    value: str, stored: str, think_dir: Path
) -> None:
    """A name without `@<version>` takes the newest installed version, and the
    record's params hold the version it took."""
    install_gaps(think_dir, 1, 2)
    params = AgentSessionParams.model_validate(
        {**PARAMS, "think_dist": "profile", "think_profile": value}
    )
    assert params.think_profile == stored
    assert params.model_dump(mode="json")["think_profile"] == stored


@pytest.mark.parametrize(
    ("versions", "extra", "message"),
    [
        (
            (1, 2),
            {"think_profile": "test-gaps@3"},
            (
                "think_profile test-gaps@3 is not installed; installed: test-gaps@1, "
                "test-gaps@2"
            ),
        ),
        (
            (),
            {"think_profile": "x"},
            "think_profile x is not installed; installed: none",
        ),
        ((), {}, "think_dist=profile needs think_profile; installed: none"),
        (
            (1,),
            {"think_ms": 5.0},
            "think_dist=profile needs think_profile; installed: test-gaps@1",
        ),
        (
            (1,),
            {"think_dist": "exponential", "think_profile": "test-gaps"},
            "think_profile needs think_dist=profile",
        ),
        (
            (1,),
            {"think_profile": "test-gaps", "think_ms": 5.0},
            (
                "think_dist=profile takes its gaps from think_profile; leave think_ms "
                "at 0 and scale the profile with think_scale"
            ),
        ),
        # Breaks the last rule too, which is checked after it.
        (
            (1,),
            {
                "think_profile": "test-gaps",
                "think_ms": 5.0,
                "edit_mode": "inplace",
                "start_method": "hardlink",
            },
            (
                "think_dist=profile takes its gaps from think_profile; leave think_ms "
                "at 0 and scale the profile with think_scale"
            ),
        ),
    ],
)
def test_think_profile_rules(
    versions: tuple[int, ...], extra: dict[str, Any], message: str, think_dir: Path
) -> None:
    install_gaps(think_dir, *versions)
    with pytest.raises(ValidationError) as err:
        AgentSessionParams.model_validate({**PARAMS, "think_dist": "profile", **extra})
    assert [e["msg"] for e in err.value.errors()] == [f"Value error, {message}"]


@pytest.mark.parametrize(
    ("duration_s", "think_ns"),
    [
        (None, {"n": 3, "p50": 620304, "p99": 1357715, "max": 1357715}),
        (0.002, {"n": 2, "p50": 576456, "p99": 1357715, "max": 1357715}),
    ],
)
def test_think_raw_counts_only_steps_that_ran(
    duration_s: float | None, think_ns: dict[str, int], tmp_path: Path
) -> None:
    """The steady raw doc's `think_ns` summarizes the planned gap of each step the
    agents ran: steps 0 to 2 of agent 0 at `think_ms` 1 without a stonewall, and
    only steps 0 and 1 under a 2 ms stonewall, where step 2 falls due at 2554475 ns
    and never runs."""
    params = AgentSessionParams.model_validate(
        {**PARAMS, "think_ms": 1.0, "duration_s": duration_s}
    )
    scenario, ctx = set_up(tmp_path, params)
    run_phase(scenario, ctx, params, "startup")
    run_phase(scenario, ctx, params, "steady")
    assert ctx.raw_docs["steady"]["think_ns"] == think_ns


@pytest.mark.integration
@pytest.mark.parametrize(
    ("agents", "think_ns"),
    [
        (1, {"n": 3, "p50": 669395, "p99": 1215199, "max": 1215199}),
        (2, {"n": 6, "p50": 514174, "p99": 4317082, "max": 4317082}),
    ],
)
def test_think_raw_per_episode(
    agents: int, think_ns: dict[str, int], tmp_path: Path
) -> None:
    """Episode 1's steady raw doc summarizes the gaps of steps 3 to 5, 514174,
    1215199, and 669395 ns of agent 0 for seed 0 at `think_ms` 1, and with 2 agents
    also 320996, 4317082, and 98667 ns of agent 1, which plans its own steps and
    sends its gaps to the rank after the phase. Each case runs an agent.session job
    on one rank and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    s = run_session(
        tmp_path,
        {
            "think_ms": 1.0,
            "episodes": 2,
            "cleanup": True,
            "keep": False,
            "agents_per_rank": agents,
        },
    )

    assert s.code == 0, s.record["error"]
    assert s.raw("steady-1")["think_ns"] == think_ns


def test_edit_payload_offsets(tmp_path: Path) -> None:
    """An edit with payload j writes the seeded payload stream from offset j times
    the largest file's size, 1000 bytes here. Seed 0's last edits give f00000005
    payload 0, f00000002 payload 1, and f00000009 payload 4, whose first bytes sit
    at offsets 0, 1000, and 4000 of the stream's chunk 0 (computed from
    `random.Random`, Python 3.12.15)."""
    s = run_session(tmp_path, {})

    tree = s.run / "rank0" / "ws" / "d0000"
    heads = {k: (tree / f"f{k:08d}").read_bytes()[:8].hex() for k in (5, 2, 9)}
    assert (s.code, heads) == (
        0,
        {5: "cbbd0a1215645a3e", 2: "064c460633957e7e", 9: "15d22b562ae2826e"},
    )


@pytest.mark.parametrize(
    ("extra", "judged", "wall"),
    [
        pytest.param({}, {}, 30042, id="private"),
        # Each of a step's 2 reads is hashed at 500 ns after the step's span, so the
        # window holds 3000 ns more than the steps.
        pytest.param(
            {"share": "tree"},
            {"read_check": {"n": 3, "ops": 6, "ns": 3000}},
            33042,
            id="tree",
        ),
    ],
)
def test_step_part_ns(
    extra: dict[str, Any],
    judged: dict[str, dict[str, int]],
    wall: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each part of a steady step adds the clock time it took to its sum, and a step's
    latency holds its file ops and not the hashing of its reads."""
    params = AgentSessionParams.model_validate({**PARAMS, **extra})
    scenario, ctx = set_up(tmp_path, params)
    clock = ctx.clock
    assert isinstance(clock, FakeClock)
    advance = clock.advance

    class CostlyHash:
        def __init__(self, data: memoryview) -> None:
            advance(500)
            self.real = hashlib.blake2b(data)

        def digest(self) -> bytes:
            return self.real.digest()

    monkeypatch.setattr(agent, "blake2b", CostlyHash)

    def costly(fn: Callable[..., Any], ns: int) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            clock.advance(ns)
            return fn(*args)

        return call

    monkeypatch.setattr(
        agent, "os", OsWith(lstat=costly(os.lstat, 1000), replace=costly(os.replace, 7))
    )
    run_phase(scenario, ctx, params, "startup")
    steady = run_phase(scenario, ctx, params, "steady")

    # 3 steps of 10 lstats at 1 us and 2 replaces at 7 ns; reads and the note cost 0.
    assert ctx.raw_docs["steady"]["step_part_ns"] == {
        "lstat_pass": {"n": 3, "ops": 30, "ns": 30000},
        "search": {"n": 3, "ops": 6, "ns": 0},
        "edit": {"n": 3, "ops": 6, "ns": 42},
        "note": {"n": 3, "ops": 3, "ns": 0},
        **judged,
    }
    assert steady.latencies_ns == array("q", [10014, 10014, 10014])
    assert steady.t1_ns - steady.t0_ns == wall


def test_peer_reads(tmp_path: Path, in_step_order: StepOrder) -> None:
    """A peer read takes the peer's last whole note, and nothing before its first."""
    params = AgentSessionParams.model_validate({**PARAMS, "peer_reads": 1})
    ranks = in_step_order(
        [functools.partial(set_up, tmp_path, params, r, 2) for r in range(2)]
    )
    for scenario, ctx in ranks:
        run_phase(scenario, ctx, params, "startup")

    # Agent 1 reads agent 0's notes before agent 0 has written any, then agent 0
    # reads agent 1's after its 3 steps.
    steady = [run_phase(*ranks[r], params, "steady").bytes for r in (1, 0)]

    assert steady == [12768, 12768 + 3 * 256]


SCHEDSTAT = os.path.exists(f"/proc/{os.getpid()}/task/{os.getpid()}/schedstat")
"""Whether this kernel gives the schedstat file that `cpu.run_delay_ns`
reads."""


def fake_tasks(root: Path, pid: str, tid: str, text: str) -> None:
    """Write the schedstat file of thread `tid` of process `pid` under the
    fake root `root`."""
    (root / "proc" / pid / "task" / tid).mkdir(parents=True, exist_ok=True)
    (root / "proc" / pid / "task" / tid / "schedstat").write_text(text)


def test_run_delay_sums_every_thread_and_unread_is_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait of a process is the second schedstat field summed over its
    threads. A missing file, as on a kernel without CONFIG_SCHED_INFO, a
    malformed one, and a process with no task dir read None, never 0."""
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)
    for pid, tid, text in (
        ("41", "41", "100 250 3\n"),
        ("41", "42", "5 750 1\n"),
        ("self", "7", "9 60 2\n"),
        ("43", "43", "100\n"),
    ):
        fake_tasks(tmp_path, pid, tid, text)
    (tmp_path / "proc/44/task/44").mkdir(parents=True)
    got = [cpu.run_delay_ns(p)() for p in (41, None, 43, 44, 45)]
    assert got == [1000, 60, None, None, None]


def test_run_delay_is_null_when_a_thread_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread that ends between two reads takes its wait out of the sum, so
    the second read is null even though the sum rose, a read after it counts
    again, and a thread that starts adds its wait."""
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)
    fake_tasks(tmp_path, "41", "41", "0 250 1\n")
    fake_tasks(tmp_path, "41", "42", "0 750 1\n")
    read = cpu.run_delay_ns(41)
    got = [read()]
    (tmp_path / "proc/41/task/42/schedstat").unlink()
    (tmp_path / "proc/41/task/42").rmdir()
    fake_tasks(tmp_path, "41", "41", "0 2000 1\n")
    got += [read(), read()]
    fake_tasks(tmp_path, "41", "43", "0 5 1\n")
    got.append(read())
    assert got == [1000, None, 2000, 2005]
    assert cpu.counter_rise(2005, 2000) is None


@pytest.mark.integration
@needs_git
@pytest.mark.skipif(not SCHEDSTAT, reason="no schedstat")
def test_git_worktree_agents_have_no_cpu_wait(tmp_path: Path) -> None:
    """Under `start_method=git_worktree` an agent runs git in child
    processes, whose wait no read of the agent's threads holds, so every
    phase gives a null wait for every agent where schedstat exists. It starts git
    children and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    s = run_session(tmp_path, {**GIT, "agents_per_rank": 2})

    assert s.code == 0, s.record["error"]
    phases = [p["name"] for p in s.record["phases"]]
    assert [s.raw(p)["cpu"]["run_delay_ns"] for p in phases] == [[None, None]] * len(
        phases
    )


@pytest.mark.integration
def test_think_agents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It forks worker processes and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    # Two allowed CPUs, so `allowed_cpus` differs from `cpus` on a larger host.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    s = run_session(tmp_path, {"agents_per_rank": 2, "think_ms": 10.0})

    assert s.code == 0, s.record["error"]
    steady, raw = s.record["phases"][1], s.raw("steady")
    # The gaps of agents 0 and 1 sum to 25544755 and 17380658 ns for seed 0
    # (measured, Python 3.12.15), and each agent paces itself, so the window holds
    # the larger, which spans more than one 10 ms tick of /proc/stat.
    assert (steady["ops"], raw["lag_ns"]["n"]) == (6, 6)
    assert steady["wall_ns"] >= 25544755
    assert raw["agent_think_ns"] == [25544755, 17380658]
    assert sorted(raw) == [
        "agent_cpu",
        "agent_ops",
        "agent_think_ns",
        "coordinator",
        "cpu",
        "lag_ns",
        "release_ns",
        "step_part_ns",
        "think_ns",
    ]
    ancestors = (
        []
        if clientstats.cgroup_dir() is None
        else ["cgroup_inode", "cpu_max_ancestors"]
    )
    assert sorted(raw["cpu"]) == sorted(
        [
            "allowed_cpus",
            "busy_pct",
            "cgroup",
            "cgroup_layout",
            "cgroup_ns_root",
            "cpu_max",
            "cpus",
            "limit_writes",
            "limits_held",
            "procs_listed",
            "procs_writes",
            "quota_cgroup",
            "run_delay_ns",
            "share_writes",
            "throttled_local_us",
            "throttled_us",
            *ancestors,
        ]
    )
    delays = raw["cpu"]["run_delay_ns"]
    assert [isinstance(d, int) and d >= 0 for d in delays] == [SCHEDSTAT] * 2
    assert raw["cpu"]["allowed_cpus"] == 2
    assert raw["cpu"]["limits_held"] is True
    assert 0 <= raw["cpu"]["busy_pct"] <= 100


def test_cpu_reads_outside_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner reads `/proc/stat` before its last agreement ahead of each phase's
    `t0` and just after its `t1`, and the phase's `cpu` raw field comes from those
    two texts."""
    clock = TickingClock()
    texts = itertools.cycle(
        ["cpu0 100 0 100 800 0 0 0 0 0 0\n", "cpu0 150 0 150 900 0 0 0 0 0 0\n"]
    )
    events: list[str] = []

    def slow_proc_stat() -> str:
        events.append("stat")
        clock.advance(10**9)
        return next(texts)

    def logged(name: str, f: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            events.append(name)
            return f(*args, **kwargs)

        return call

    monkeypatch.setattr(runner, "_proc_stat", slow_proc_stat)
    monkeypatch.setattr(runner, "_agree", logged("agree", runner._agree))
    monkeypatch.setattr(runner, "_timed_phase", logged("window", runner._timed_phase))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    s = run_session(tmp_path, {}, clock=clock)

    # Each read costs 1 s on a clock that each other reading moves 1 ns, so a read
    # inside a window would take its wall_ns past 1 s. Busy ticks grow by 100 of
    # 200, so cpu0 is 50 percent busy.
    assert s.code == 0, s.record["error"]
    assert [(p["name"], p["wall_ns"] < 10**9) for p in s.record["phases"]] == [
        ("startup", True),
        ("steady", True),
    ]
    assert [s.raw(name)["cpu"]["busy_pct"] for name in ("startup", "steady")] == [
        50.0,
        50.0,
    ]
    # A read between the agreement and t0 would land in start_spread_ns, since
    # each rank's read takes its own time.
    windows = [i for i, e in enumerate(events) if e == "window"]
    assert [events[i - 2 : i + 2] for i in windows] == [
        ["stat", "agree", "window", "stat"],
        ["stat", "agree", "window", "stat"],
    ]
    assert events.count("stat") == 4


@pytest.mark.parametrize(
    ("before", "after", "cpus", "share"),
    [
        pytest.param(
            "cpu0 100 0 100 800 0 0 0 0 0 0\n",
            "cpu0 150 0 150 900 0 0 0 0 0 0\n",
            {0},
            50.0,
            id="busy",
        ),
        pytest.param(
            "cpu0 0 0 0 0 0 0 0 0 0 0\n",
            "cpu0 10 0 0 30 60 0 0 0 0 0\n",
            {0},
            10.0,
            id="iowait",
        ),
        pytest.param(
            "cpu  0 0 0 0 0 0 0 0 0 0\ncpu0 0 0 0 0 0 0 0 0 0 0\n"
            "cpu1 0 0 0 0 0 0 0 0 0 0\nintr 7\n",
            "cpu  90 0 0 10 0 0 0 0 0 0\ncpu0 80 0 0 0 0 0 0 0 0 0\n"
            "cpu1 10 0 0 10 0 0 0 0 0 0\nintr 9\n",
            {1},
            50.0,
            id="allowed",
        ),
        pytest.param(
            "cpu0 5 0 0 5 0 0 0 0 0 0\n",
            "cpu0 5 0 0 5 0 0 0 0 0 0\n",
            {0},
            None,
            id="no-tick",
        ),
    ],
)
def test_node_cpu(before: str, after: str, cpus: set[int], share: float | None) -> None:
    assert node_cpu(before, after, cpus) == share


def usage(utime: float, stime: float, nvcsw: int, nivcsw: int) -> Any:
    """A `struct_rusage` with these four fields and every other field 0."""
    return resource.struct_rusage((utime, stime, *[0] * 12, nvcsw, nivcsw))


def test_rusage_delta() -> None:
    own = (usage(1.5, 0.25, 10, 2), usage(31.5, 0.75, 110, 7))
    children = (usage(2.0, 0.5, 4, 1), usage(2.3, 0.7, 9, 3))

    assert rusage_delta(own, children) == {
        "user_us": 30000000,
        "system_us": 500000,
        "voluntary_switches": 100,
        "involuntary_switches": 5,
        "child_user_us": 300000,
        "child_system_us": 200000,
    }


def cgroup_tree(root: Path, cgroup: str, files: dict[str, str]) -> None:
    """Write `/proc/self/cgroup` as `cgroup` under `root`, and each of `files` in
    the cgroup v2 directory `/sys/fs/cgroup/job/step` there."""
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/cgroup").write_text(cgroup)
    step = root / "sys/fs/cgroup/job/step"
    step.mkdir(parents=True)
    for name, text in files.items():
        (step / name).write_text(text)


@pytest.mark.parametrize(
    ("fail_stop", "fail_watch_close", "expected_code", "expected_error"),
    [
        pytest.param(False, False, 0, None, id="healthy"),
        pytest.param(
            True,
            False,
            4,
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
            True,
            4,
            {
                "kind": "scenario_error",
                "message": "[Errno 5] Input/output error; also failed, scenario_error: "
                "[Errno 9] Bad file descriptor",
                "rank": 0,
                "capability": None,
            },
            id="stop-eio-and-watch-close-ebadf",
        ),
    ],
)
def test_release_closes_watch_even_if_stop_raises(
    fail_stop: bool,
    fail_watch_close: bool,
    expected_code: int,
    expected_error: dict[str, object] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release closes the rank's limit watch even if stop raises. The record
    keeps the stop error with the close error as a note."""
    group = tmp_path / "cgroup"
    group.mkdir()
    for name in (*cpu.LIMIT_FILES, *cpu.SHARE_FILES, *cpu.MEMBER_FILES):
        (group / name).write_text("")
    monkeypatch.setattr(cpu, "v2_mount", lambda: SimpleNamespace(point=group))
    monkeypatch.setattr(agent, "cgroup_dir", lambda: group)
    found = cpu.CpuCgroup(group, "0::/", None, None, "v2", False)
    monkeypatch.setattr(cpu, "cpu_cgroup", lambda kind: found)
    stop = workers.Workers.stop
    close_watch = cpu.LimitWatch.close

    def stop_with_fault(self: workers.Workers, ctx: RunContext) -> None:
        stop(self, ctx)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def close_watch_with_fault(self: cpu.LimitWatch) -> None:
        close_watch(self)
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))

    def watches() -> int:
        links = []
        for fd in os.listdir("/proc/self/fd"):
            with suppress(OSError):  # the fd of the listing itself is gone
                links.append(os.readlink(f"/proc/self/fd/{fd}"))
        return links.count("anon_inode:inotify")

    if fail_stop:
        monkeypatch.setattr(workers.Workers, "stop", stop_with_fault)
    if fail_watch_close:
        monkeypatch.setattr(cpu.LimitWatch, "close", close_watch_with_fault)
    before = watches()
    s = run_session(tmp_path, {"agents_per_rank": 2, "iterations": 1})

    assert s.raw("steady")["cpu"]["limit_writes"] == 0
    assert (s.code, s.record["error"]) == (expected_code, expected_error)
    assert watches() == before


@pytest.mark.parametrize(
    ("cgroup", "files", "quota"),
    [
        pytest.param(
            "0::/job/step\n",
            {"cpu.max": "6400000 100000\n"},
            {"quota_us": 6400000, "period_us": 100000},
            id="quota",
        ),
        pytest.param(
            "0::/job/step\n",
            {"cpu.max": "max 100000\n"},
            {"quota_us": None, "period_us": 100000},
            id="max",
        ),
        pytest.param("0::/job/step\n", {}, None, id="no-cpu-max"),
        pytest.param(
            "4:cpu,cpuacct:/job/step\n",
            {"cpu.max": "6400000 100000\n"},
            None,
            id="v1",
        ),
    ],
)
def test_cgroup_cpu_max(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cgroup: str,
    files: dict[str, str],
    quota: CpuMax | None,
) -> None:
    """A `max` quota reads as None inside the entry, and a quota that cannot be
    read, with no `cpu.max` or no cgroup v2 line, reads as None for the whole
    entry."""
    cgroup_tree(tmp_path, cgroup, files)
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)

    assert cpu_max(clientstats.cgroup_dir()) == quota


@pytest.mark.parametrize(
    ("changed", "second", "throttled"),
    [
        ("cpu.stat", "usage_usec 9\nthrottled_usec 2500\n", (2000, 0)),
        ("cpu.stat", None, (None, 0)),
        ("cpu.stat", "usage_usec 9\nthrottled_usec 100\n", (None, 0)),
        ("cpu.stat.local", "throttled_usec 2500\n", (0, 2000)),
        ("cpu.stat.local", None, (0, None)),
        ("cpu.stat.local", "throttled_usec 100\n", (0, None)),
    ],
    ids=[
        "stat-rise",
        "stat-unreadable",
        "stat-reset",
        "local-rise",
        "local-unreadable",
        "local-reset",
    ],
)
def test_throttled_delta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
    second: str | None,
    throttled: tuple[int | None, int | None],
) -> None:
    """The steady `cpu` raw field holds `throttled_us` and `throttled_local_us`,
    the rise of `throttled_usec` in the rank's `cpu.stat` and in its
    `cpu.stat.local` between the reads around the phase, each None when either
    read fails or the counter falls, beside the quotas read in setup and the
    cgroup line. In the steady window the file `changed` rises to, falls to, or
    loses its line for `second`, and the other file stays still. The fake tree
    has the shape of a parent limit, values only: a 2-CPU quota on `job`, none
    on the rank's `step`. The allocation is known from the quotas alone. Other
    phases hold no throttled time."""
    root = tmp_path / "root"
    cgroup_tree(
        root,
        "0::/job/step\n",
        {
            "cpu.max": "max 100000\n",
            "cpu.stat": "usage_usec 1\nthrottled_usec 500\n",
            "cpu.stat.local": "throttled_usec 500\n",
        },
    )
    (root / "sys/fs/cgroup/job/cpu.max").write_text("200000 100000\n")
    stat = root / "sys/fs/cgroup/job/step" / changed

    def change() -> None:
        if second is None:
            stat.unlink()
        else:
            stat.write_text(second)

    monkeypatch.setattr(clientstats, "ROOT", root)
    params = AgentSessionParams.model_validate(PARAMS)
    scenario, ctx = set_up(tmp_path, params)
    run_phase(scenario, ctx, params, "startup")
    run_phase(scenario, ctx, params, "steady", during=change)

    startup, steady = ctx.raw_docs["startup"]["cpu"], ctx.raw_docs["steady"]["cpu"]
    assert "throttled_us" not in startup
    assert "throttled_local_us" not in startup
    assert (steady["throttled_us"], steady["throttled_local_us"]) == throttled
    assert (startup["cgroup"], startup["cgroup_ns_root"]) == ("0::/job/step", False)
    assert steady["cpu_max_ancestors"] == [{"quota_us": 200000, "period_us": 100000}]
    assert known_allocation([ctx.raw_docs["steady"]]) == (2.0,)


def test_throttled_reads_outside_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner reads each `throttled_usec` beside `/proc/stat`, before its last
    agreement ahead of each phase's `t0` and just after its `t1`, so no read
    lies in a phase window or between any two op spans, and the steady `cpu`
    raw field holds the rise between the two reads."""
    clock = TickingClock()
    events: list[str] = []
    counts = itertools.count()

    def slow_throttled(_cgroup: Path | None, stat: str) -> int:
        events.append(stat)
        clock.advance(10**9)
        return 100 * next(counts)

    def logged(name: str, f: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            events.append(name)
            return f(*args, **kwargs)

        return call

    monkeypatch.setattr(cpu, "throttled_usec", slow_throttled)
    monkeypatch.setattr(runner, "_agree", logged("agree", runner._agree))
    monkeypatch.setattr(runner, "_timed_phase", logged("window", runner._timed_phase))
    s = run_session(tmp_path, {}, clock=clock)

    # Each read costs 1 s on a clock that each other reading moves 1 ns, so a read
    # inside a window would take its wall_ns past 1 s.
    assert s.code == 0, s.record["error"]
    assert [(p["name"], p["wall_ns"] < 10**9) for p in s.record["phases"]] == [
        ("startup", True),
        ("steady", True),
    ]
    windows = [i for i, e in enumerate(events) if e == "window"]
    assert [events[i - 3 : i + 3] for i in windows] == [
        ["cpu.stat", "cpu.stat.local", "agree", "window", "cpu.stat", "cpu.stat.local"]
    ] * 2
    # The reads give 0 and 100 before startup, 200 and 300 after it, 400 and 500
    # before steady, and 600 and 700 after it.
    steady = s.raw("steady")["cpu"]
    assert (steady["throttled_us"], steady["throttled_local_us"]) == (200, 200)


@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
def test_steady_raw_doc_has_agent_cpu(shm: Path, agents: int) -> None:
    """The steady raw doc holds one CPU entry and one pause time, 0 without think
    time, per agent of the rank, forked or in the rank's process, and the startup
    raw doc holds neither. A default step starts no child process."""
    extra = {"agents_per_rank": agents, "duration_s": 1, "think_ms": 0.0}
    s = run_session(shm, extra)

    assert s.code == 0, s.record["error"]
    steady = s.raw("steady")
    assert len(steady["agent_cpu"]) == agents
    for entry in steady["agent_cpu"]:
        assert sorted(entry) == [
            "child_system_us",
            "child_user_us",
            "involuntary_switches",
            "system_us",
            "user_us",
            "voluntary_switches",
        ]
        assert entry["user_us"] + entry["system_us"] > 0
        assert (entry["child_user_us"], entry["child_system_us"]) == (0, 0)
    assert "cpu_max" in steady["cpu"]
    assert steady["agent_think_ns"] == [0] * agents
    assert "agent_cpu" not in s.raw("startup")
    assert "agent_think_ns" not in s.raw("startup")
    assert [p["child"] for p in s.record["phases"]] == [None, None]


@pytest.mark.integration
@needs_git
def test_git_children_counted(tmp_path: Path) -> None:
    """The agent's CPU entry counts the git children its steps waited for. It starts
    git children and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""
    s = run_session(tmp_path, {**GIT, "git_status": True})

    assert s.code == 0, s.record["error"]
    [entry] = s.raw("steady")["agent_cpu"]
    assert entry["child_user_us"] + entry["child_system_us"] > 0


@pytest.mark.parametrize(
    ("extra", "moved", "offloaded"),
    [
        ({"start_method": "copy"}, [30000], [0]),
        ({"start_method": "hardlink"}, [10000], [0]),
        pytest.param(
            {"start_method": "untar"}, [30000], [0], marks=pytest.mark.integration
        ),
        pytest.param(
            {"start_method": "copy_file_range"},
            [10000],
            [10000],
            marks=needs_copy_file_range,
        ),
        ({"share": "dir"}, [30000], [0]),
        pytest.param(GIT, [None], [None], marks=[needs_git, pytest.mark.integration]),
        ({"share": "tree", "agents_per_rank": 2}, [10000, 10000], [0, 0]),
    ],
    ids=["copy", "hardlink", "untar", "copy_file_range", "dir", "git", "tree"],
)
def test_startup_moved_bytes(
    tmp_path: Path,
    extra: dict[str, Any],
    moved: list[int | None],
    offloaded: list[int | None],
) -> None:
    """The startup raw doc holds, per agent, the bytes its start op's own reads and
    writes moved, the read-back of the 10000-byte tree included, and the bytes it
    asked the kernel to copy: `copy` and `untar` read and write the tree before the
    read-back, and git's IO is its own. The record still counts the read-back. Its
    `git` and `untar` cases run an agent.session job on one rank and took 1.5 s or
    more in each of two local 2-CPU runs, so they run with the integration tests."""
    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    startup = s.raw("startup")
    assert startup["startup_moved_bytes"] == moved
    assert startup["startup_offloaded_bytes"] == offloaded
    assert s.phases()[0] == ("startup", len(moved), 10000 * len(moved))


@pytest.mark.parametrize(
    ("got", "moved"), [(0, [29000]), (1001, [30001])], ids=["empty", "long"]
)
def test_startup_reports_a_short_or_long_read(
    got: int, moved: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One startup read returns zero or too many bytes for an intact workspace
    file. The run reports the short or long read and records 29000 or 30001 bytes
    moved for the agent."""
    read_whole = agent._read_whole
    skipped = False

    def read_wrong_size(
        path: str, buf: AlignedBuffer, keep: memoryview | None = None
    ) -> int:
        nonlocal skipped
        if not skipped and path.endswith("rank0/ws/d0000/f00000005"):
            skipped = True
            return got
        return read_whole(path, buf, keep)

    monkeypatch.setattr(agent, "_read_whole", read_wrong_size)

    s = run_session(tmp_path, {})

    assert (s.code, s.record["status"], s.raw("startup")["startup_moved_bytes"]) == (
        4,
        "failed",
        moved,
    )
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": f"agent 0 startup read {s.run}/rank0/ws/d0000/f00000005: "
        f"{got} of 1000 bytes",
        "rank": 0,
        "capability": None,
    }


def test_startup_names_the_first_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two startup reads each return half the bytes of an intact workspace file.
    The run names the first short read and records 29000 bytes moved."""
    read_whole = agent._read_whole
    files = ("rank0/ws/d0000/f00000003", "rank0/ws/d0000/f00000005")
    shortened: set[str] = set()

    def read_short(
        path: str, buf: AlignedBuffer, keep: memoryview | None = None
    ) -> int:
        got = read_whole(path, buf, keep)
        if path.endswith(files) and path not in shortened:
            shortened.add(path)
            return got // 2
        return got

    monkeypatch.setattr(agent, "_read_whole", read_short)

    s = run_session(tmp_path, {})

    assert (s.code, s.record["status"], s.raw("startup")["startup_moved_bytes"]) == (
        4,
        "failed",
        [29000],
    )
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": f"agent 0 startup read {s.run}/rank0/ws/d0000/f00000003: "
        "500 of 1000 bytes",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("extra", "g", "filename", "moved"),
    [
        ({}, 0, "f00000005", [29500]),
        ({"agents_per_rank": 2}, 1, "f00000000", [30000, 29500]),
    ],
    ids=["in-process", "forked"],
)
def test_startup_reports_truncated_workspace_file(
    extra: dict[str, Any],
    g: int,
    filename: str,
    moved: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One agent starts with a truncated workspace file that its first steady step
    would edit. Startup reports that agent's short read and records the bytes each
    agent moved."""
    start = AgentSession._start
    file = f"rank{g}/ws/d0000/{filename}"

    def shorten_copy(
        self: AgentSession,
        ctx: RunContext,
        params: AgentSessionParams,
        ws: str,
        view: Sequence[str],
        *args: Any,
    ) -> list[int] | None:
        copied = start(self, ctx, params, ws, view, *args)
        path = f"{ctx.target}/prism-agent/{ctx.run_id}/{file}"
        if path in view:
            os.truncate(path, 500)
        return copied

    monkeypatch.setattr(AgentSession, "_start", shorten_copy)

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["status"], s.raw("startup")["startup_moved_bytes"]) == (
        4,
        "failed",
        moved,
    )
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": f"agent {g} startup read {s.run}/{file}: 500 of 1000 bytes",
        "rank": 0,
        "capability": None,
    }


def test_startup_judges_the_read_backs_kept_before_a_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One startup read reports half its bytes, and a later file is missing. The
    run reports the short read first and names the missing file after it."""
    read_whole = agent._read_whole
    start = AgentSession._start
    shortened = False

    def read_short(
        path: str, buf: AlignedBuffer, keep: memoryview | None = None
    ) -> int:
        nonlocal shortened
        got = read_whole(path, buf, keep)
        if not shortened and path.endswith("rank0/ws/d0000/f00000003"):
            shortened = True
            return got // 2
        return got

    def remove_copy(
        self: AgentSession,
        ctx: RunContext,
        params: AgentSessionParams,
        ws: str,
        view: Sequence[str],
        *args: Any,
    ) -> list[int] | None:
        copied = start(self, ctx, params, ws, view, *args)
        path = f"{ctx.target}/prism-agent/{ctx.run_id}/rank0/ws/d0000/f00000005"
        if path in view:
            os.unlink(path)
        return copied

    monkeypatch.setattr(agent, "_read_whole", read_short)
    monkeypatch.setattr(AgentSession, "_start", remove_copy)

    s = run_session(tmp_path, {})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"agent 0 startup read {s.run}/rank0/ws/d0000/f00000003: "
            "500 of 1000 bytes; rank 0 also failed, scenario_error: "
            "[Errno 2] No such file or directory: "
            f"'{s.run}/rank0/ws/d0000/f00000005'",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(
    ("extra", "startup", "steady"),
    [
        ({"agents_per_rank": 1, "git_status": True, "commit": True}, 1, 9),
        ({"agents_per_rank": 2, "git_status": True}, 2, 6),
    ],
    ids=["in-process", "forked"],
)
def test_agent_git_children_recorded(
    tmp_path: Path, extra: dict[str, Any], startup: int, steady: int
) -> None:
    """Each phase's `child` counts the git children of every agent of the rank: one
    `reset --hard` per agent in startup, and per step one `git status` under
    `git_status` and a `git add` and a `git commit` under `commit`. Their IO is
    unknown, since the agents' own file IO counts in the same counters, and their
    `groups_live` is None, since no wait follows the kill of a git child's group.
    Each case starts git children and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    s = run_session(tmp_path, {**GIT, **extra})

    assert s.code == 0, s.record["error"]
    children = {p["name"]: p["child"] for p in s.record["phases"]}
    for name, n in (("startup", startup), ("steady", steady)):
        child = children[name]
        assert (child["children"], child["exit_codes"], child["groups_live"]) == (
            n,
            {"0": n},
            None,
        )
        assert child["user_us"] + child["system_us"] > 0
        assert child["io"] is None
        assert child["io_unknown"] == (
            "rank 0: children of agent processes; "
            "the agents' own file IO cannot be told apart"
        )


def run_thread_ranks(
    n: int, base: Path, extra: dict[str, Any], nodes: int = 1
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `n` ranks of `agent.session` with `PARAMS` and `extra` on `base/target` as
    threads over a loopback rendezvous, as `nodes` nodes of equal size, and return
    the exit code of each rank that returned, by rank, and the record."""
    target, out = base / "target", base / "out"
    target.mkdir(exist_ok=True)

    def rank_main(rank: int, rdzv: str) -> int:
        env = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(n),
            "PRISM_LOCAL_RANK": str(rank % (n // nodes)),
            "PRISM_LOCAL_WORLD_SIZE": str(n // nodes),
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            "agent.session", str(target), {**PARAMS, **extra}, out, environ=env
        )

    codes = run_rank_threads(n, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


@pytest.mark.integration
def test_shared_verify_mismatch_survives_a_rank_lost_in_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` rank 0's verify reads back its agent's changed note, and
    rank 1 is lost as its verify starts, after the exchange of the step counts,
    so rank 0 meets the loss at the runner's agreement on verify. The record
    keeps the note's `verify_mismatch`, with the loss after it. It runs agent.session
    on thread ranks and took over 2 s in a floor-check run on CI, so it runs with the
    integration tests."""
    verify = AgentSession.verify

    def changed_or_lost(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        rewrite_note(ctx.target / "prism-agent" / ctx.run_id)
        verify(self, ctx, params)

    monkeypatch.setattr(AgentSession, "verify", changed_or_lost)
    codes, record = run_thread_ranks(2, tmp_path, {"share": "tree"})
    note = f"{tmp_path}/target/prism-agent/{record['run_id']}/notes/r00000.log"
    message = (
        f"{note} has another note than step 0 wrote; rank 1 also failed, rank_lost: "
        "lost rank 1"
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        {0: 4},
        "verify_mismatch",
        message,
    )


@pytest.mark.integration
@needs_git
def test_worktrees_of_every_rank(tmp_path: Path) -> None:
    """Rank 0 adds the worktree of every rank's agent. It starts git children and
    took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    codes, record = run_thread_ranks(2, tmp_path, GIT)

    assert codes == {0: 0, 1: 0}, record["error"]
    rows = [(p["name"], p["ops"], p["bytes"]) for p in record["phases"]]
    assert rows == TWO_AGENTS


def test_a_marker_lookup_that_raises_on_one_rank_fails_every_ranks_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` rank 1's lookup of the shared tree's marker runs out of
    file descriptors, which raises: every rank fails setup with rank 1's error,
    and the run directory is gone after teardown."""
    real = faults_module.exists_listed

    def lookup(path: str) -> bool:
        if threading.current_thread().name == "rank1":
            spent = OSError(errno.EMFILE, os.strerror(errno.EMFILE))
            classify(spent, "listdir", os.path.dirname(path))
        return real(path)

    monkeypatch.setattr(agent, "exists_listed", lookup)
    codes, record = run_thread_ranks(2, tmp_path, {"share": "tree", "keep": False})

    run = tmp_path / "target" / "prism-agent" / record["run_id"]
    assert (codes, record["error"], run.exists()) == (
        {0: 4, 1: 4},
        {
            "kind": "scenario_error",
            "message": f"listdir of {run} raised EMFILE: the client ran out of file "
            "descriptors, a client limit and not a storage error; raise "
            "RLIMIT_NOFILE or fs.file-max",
            "rank": 1,
            "capability": None,
        },
        False,
    )


def test_cpu_reads_that_fail_on_one_rank_fail_every_ranks_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's CPU reads cannot start, as when its cgroup files cannot be read:
    every rank fails setup with rank 1's error."""
    real = cpu.CpuReads

    def planted(*args: Any, **kwargs: Any) -> Any:
        if threading.current_thread().name == "rank1":
            raise OSError(errno.EIO, "planted in rank 1's cpu reads")
        return real(*args, **kwargs)

    monkeypatch.setattr(agent, "CpuReads", planted)
    codes, record = run_thread_ranks(2, tmp_path, {})

    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {
            "kind": "scenario_error",
            "message": "[Errno 5] planted in rank 1's cpu reads",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"share": "tree"}, id="tree"),
        pytest.param(
            GIT, id="git_worktree", marks=[needs_git, pytest.mark.integration]
        ),
    ],
)
def test_setup_rank_builds(
    extra: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With setup_rank=1, rank 1 alone makes the run directory, the source tree,
    and the shared tree, and under `git_worktree` checks the objects it had git
    write. Its `git_worktree` case starts git children and took 1.5 s or more in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    made: list[tuple[str, str]] = []
    real = os.makedirs

    def makedirs(name: str, mode: int = 0o777, exist_ok: bool = False) -> None:
        if not os.path.isdir(name):
            made.append((threading.current_thread().name, name))
        real(name, mode, exist_ok)

    monkeypatch.setattr(os, "makedirs", makedirs)
    codes, record = run_thread_ranks(2, tmp_path, {**extra, "setup_rank": 1})

    assert codes == {0: 0, 1: 0}, record["error"]
    run = f"{tmp_path}/target/prism-agent/{record['run_id']}"
    built = (f"{run}/src", f"{run}/shared")
    makers = {who for who, path in made if path == run or path.startswith(built)}
    assert makers == {"rank1"}


def test_setup_rank_build_failure_fails_every_rank_with_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With setup_rank=1, rank 1's build of the source tree meets ENOSPC inside
    the step that every rank agrees on, so both ranks fail with rank 1's error."""
    build = AgentSession._build_source

    def planted(self: AgentSession, ctx: RunContext, params: AgentSessionParams) -> Any:
        if ctx.rank.rank == 1:
            raise OSError(errno.ENOSPC, "planted in the setup rank's build")
        return build(self, ctx, params)

    monkeypatch.setattr(AgentSession, "_build_source", planted)

    codes, record = run_thread_ranks(2, tmp_path, {"setup_rank": 1})

    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {
            "kind": "scenario_error",
            "message": "[Errno 28] planted in the setup rank's build",
            "rank": 1,
            "capability": None,
        },
    )


def test_setup_rank_refused(tmp_path: Path) -> None:
    """A setup_rank beyond the job fails every rank before setup makes a file."""
    codes, record = run_thread_ranks(2, tmp_path, {"setup_rank": 2})

    assert (codes, record["error"]) == (
        {0: 2, 1: 2},
        {
            "kind": "context_conflict",
            "message": "setup_rank=2 needs at least 3 ranks, the job has 2",
            "rank": 0,
            "capability": None,
        },
    )
    assert os.listdir(tmp_path / "target") == []


@pytest.mark.parametrize(
    ("extra", "roots"),
    [
        pytest.param(
            {"peer_reads": 1}, ["target"], id="private", marks=pytest.mark.integration
        ),
        pytest.param(
            {
                "memory_target": "${PRISM_TEST_SCRATCH}",
                "scratch_target": "${PRISM_TEST_SCRATCH}",
                "peer_reads": 0,
            },
            ["scratch", "target"],
            id="scratch",
        ),
    ],
)
def test_lost_rank_keeps_the_agent_dirs(
    extra: dict[str, Any],
    roots: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 2 ends in the steady phase as a killed process does, and ranks 0 and 1
    meet the loss, so no rank runs `teardown`. Rank 0 keeps the workdir, and the
    run's `prism-agent` directories outside it, in the target and, under
    `scratch`, in the scratch target, stay, as
    docs/launch-your-own.md lists. Its `private` case runs agent.session on thread
    ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    real = AgentSession.run_phase
    # Rank 2 drops its link only once ranks 0 and 1 have ended their steady steps.
    stepped = threading.Barrier(3, timeout=HANG_S)

    def drop_rank2(
        self: AgentSession,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
    ) -> None:
        if phase.name == "steady" and ctx.rank.rank == 2:
            stepped.wait()
            ctx.comm.close()
            raise RankGone
        try:
            real(self, phase, ctx, params, rec)
        except BaseException:
            # An error of a survivor then ends rank 2's wait at once, so the test
            # reports it and not a wait that timed out.
            stepped.abort()
            raise
        if phase.name == "steady":
            stepped.wait()

    monkeypatch.setattr(AgentSession, "run_phase", drop_rank2)
    monkeypatch.setenv("PRISM_TEST_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    (tmp_path / "scratch").mkdir()

    codes, record = run_thread_ranks(3, tmp_path, {"keep": False, **extra})

    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
    )
    kept = {
        root: [
            sorted(os.listdir(tmp_path / root)),
            os.listdir(tmp_path / root / "prism-agent"),
        ]
        for root in ("scratch", "target")
        if os.listdir(tmp_path / root)
    }
    workdir = f"prism-{record['run_id']}"
    assert kept == {
        root: [
            ["prism-agent", workdir] if root == "target" else ["prism-agent"],
            [record["run_id"]],
        ]
        for root in roots
    }


# The files that setup makes and rank 0 and rank 1 must unlink, at every level.
SETUP_FILES = (
    [".shared", "notes/r00000.log", "notes/r00001.log", "src.manifest.json"]
    + ["src/d0000/f00000000", "src/d0000/f00000001"],
    ["notes/r00002.log", "notes/r00003.log"],
)
TWO_FILES = {"num_files": 2, "search_files": 1, "edit_files": 1}
TAKEN_RUN = "agent.session-20261130T000000Z-0badc0de"


@pytest.mark.parametrize(
    ("extra", "planted"),
    [
        pytest.param(
            {"share": "dir"},
            [
                "shared/ws/d0000/a00000-f00000000",
                "shared/ws/d0000/a00002-f00000000",
                "shared/ws/d0000/.p-a00001-0",
                "shared/ws/d0000/.p-a00003-0.r",
                "shared/ws/d0000/.p-append-a00002",
            ],
            id="dir",
        ),
        pytest.param(
            {"share": "tree", "probes": ["append", "mkdir"], "probe_root": "memory"},
            [
                "shared/ws/d0000/f00000000",
                "shared/ws/d0000/f00000001",
                "shared/ws/d0000/f00000001.tmp.2",
                "shared/ws/d0000/f00000001.tmp.9",
                "notes/.p-append",
                "notes/.p-edit",
                "notes/.p-a00001-0",
                "notes/.p-edit.tmp.a00003-1",
            ],
            id="tree",
        ),
    ],
)
def test_teardown_unlinks_owned_files(
    extra: dict[str, Any],
    planted: list[str],
    tmp_path: Path,
    in_step_order: StepOrder,
) -> None:
    """Rank 1 removes its own notes. Rank 0 goes last to remove its own files and
    the remaining tagged copies, shared tree, probe files, and temps."""
    two = {**TWO_FILES, "agents_per_rank": 2}
    params = AgentSessionParams.model_validate(
        {**PARAMS, **two, "keep": False, **extra}
    )
    ranks = in_step_order(
        [functools.partial(set_up, tmp_path, params, r, 2) for r in range(2)]
    )
    run = tmp_path / "prism-agent" / "r1"
    for rel in planted:
        (run / rel).touch()

    def files() -> set[str]:
        return {str(p.relative_to(run)) for p in run.rglob("*") if not p.is_dir()}

    unlinked = {}
    for r in (1, 0):
        scenario, ctx = ranks[r]
        scenario.release(ctx, params)
        before = files()
        scenario.teardown(ctx, params)
        unlinked[r] = sorted(before - files())

    assert unlinked == {
        0: sorted([*SETUP_FILES[0], *planted]),
        1: SETUP_FILES[1],
    }
    assert os.listdir(tmp_path) == []


def test_teardown_with_source_dir_removes_the_run_directory_each_rank_made(
    tmp_path: Path, in_step_order: StepOrder
) -> None:
    """Each rank removes the run directory it made on its own node. Rank 0 made
    the workspace directory both nodes share and removes that directory too."""
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    params = AgentSessionParams.model_validate(
        {
            **PARAMS,
            **TWO_FILES,
            "keep": False,
            "share": "dir",
            "source_dir": str(source),
            "workspace_target": str(workspace),
        }
    )
    nodes = [tmp_path / node for node in ("node0", "node1")]
    ranks = in_step_order(
        [
            functools.partial(set_up, node, params, rank, 2, alone=True)
            for rank, node in enumerate(nodes)
        ]
    )
    shared = workspace / "prism-agent" / "r1" / "shared" / "ws" / "d0000"
    tagged = shared / "a00001-f00000000"
    tagged.touch()
    (nodes[1] / "prism-agent" / "r1" / "left").touch()

    scenario, ctx = ranks[1]
    scenario.release(ctx, params)
    scenario.teardown(ctx, params)
    assert (os.listdir(nodes[1]), os.listdir(shared)) == ([], ["a00001-f00000000"])

    scenario, ctx = ranks[0]
    scenario.release(ctx, params)
    scenario.teardown(ctx, params)
    assert (os.listdir(nodes[0]), os.listdir(workspace), source.is_dir()) == (
        [],
        [],
        True,
    )


def test_teardown_removes_the_role_root_each_rank_made(
    tmp_path: Path, in_step_order: StepOrder
) -> None:
    """Two ranks on one node have separate memory roots. Rank 1 removes its
    memory root and leaves the shared run directory for rank 0 to remove."""
    target, mem0, mem1 = (tmp_path / name for name in ("target", "mem0", "mem1"))
    for root in (target, mem0, mem1):
        root.mkdir()
    params = AgentSessionParams.model_validate(
        {
            **PARAMS,
            **TWO_FILES,
            "keep": False,
            "share": "private",
            "memory_target": "${MEM}",
        }
    )
    (scenario0, ctx0), (scenario1, ctx1) = in_step_order(
        [functools.partial(set_up, target, params, r, 2) for r in range(2)],
        envs=[{"MEM": str(mem0)}, {"MEM": str(mem1)}],
    )
    left = target / "prism-agent" / "r1" / "left"
    left.touch()
    (mem1 / "prism-agent" / "r1" / "notes" / ".p-a00001-0").touch()

    scenario1.release(ctx1, params)
    scenario1.teardown(ctx1, params)
    assert os.listdir(mem1) == []
    assert left.exists()

    scenario0.release(ctx0, params)
    scenario0.teardown(ctx0, params)
    assert (os.listdir(target), os.listdir(mem0), os.listdir(mem1)) == ([], [], [])


@pytest.mark.integration
def test_run_removes_each_ranks_memory_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown removes both ranks' memory roots and the probe files they hold.
    This test runs rank processes because thread ranks share one `os.environ`."""
    target, mem0, mem1 = (tmp_path / name for name in ("target", "mem0", "mem1"))
    for root in (target, mem0, mem1):
        root.mkdir()
    params = {
        **PARAMS,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "memory_target": "${MEM}",
        "probes": ["create", "append"],
        "probe_root": "memory",
    }

    def ranks(world: int, rank_main: Callable[[int, str], int]) -> dict[int, int]:
        def run(rank: int, rdzv: str) -> int:
            os.environ["MEM"] = str(tmp_path / f"mem{rank}")
            return rank_main(rank, rdzv)

        return run_process_ranks(world, run)

    codes, record = run_ranks(
        "agent.session", target, params, 2, monkeypatch, ranks=ranks
    )

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(mem0),
        os.listdir(mem1),
        os.listdir(target),
    ) == ([0, 0], "ok", None, "done", [], [], ["out"])


@pytest.mark.parametrize(
    ("where", "code", "words"),
    [
        ("memory", errno.EEXIST, None),
        ("memory", errno.EIO, "[Errno 5] Input/output error"),
        ("run", errno.EEXIST, None),
    ],
    ids=["memory-eexist", "memory-eio", "run-eexist"],
)
def test_run_removes_the_role_root_whose_mkdir_fails_after_making_it(
    where: str,
    code: int,
    words: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Teardown removes a root even if its mkdir created it and then raised.
    EEXIST on either root lets the job finish, since the root it leaves is empty.
    EIO on the memory root fails both ranks."""
    target = tmp_path / "target"
    mem = tmp_path / "mem"
    target.mkdir()
    mem.mkdir()
    params = {
        **PARAMS,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "memory_target": str(mem),
        "probes": ["create", "append"],
        "probe_root": "memory",
    }
    parent = (mem if where == "memory" else target) / "prism-agent"
    real_mkdir = os.mkdir
    fired: list[str] = []

    def mkdir(
        path: str | Path, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> None:
        real_mkdir(path, mode, dir_fd=dir_fd)
        if not fired and Path(path).parent == parent:
            fired.append(threading.current_thread().name)
            raise OSError(code, os.strerror(code), path)

    monkeypatch.setattr(os, "mkdir", mkdir)
    codes, record = run_ranks("agent.session", target, params, 2, monkeypatch)

    assert fired == ["rank0"]
    result = (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(mem),
        os.listdir(target),
    )
    if words is None:
        assert result == ([0, 0], "ok", None, "done", [], ["out"])
    else:
        root = parent / record["run_id"]
        assert result == (
            [4, 4],
            "failed",
            {
                "kind": "scenario_error",
                "message": f"{words}: '{root}'",
                "rank": 0,
                "capability": None,
            },
            "done",
            [],
            ["out"],
        )


def files_in_root(root: Path) -> dict[str, bytes]:
    """Return each file's bytes by its path relative to the root."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("where", "world", "names"),
    [
        (
            "run",
            1,
            (
                "previous-owner.txt",
                "src/theirs.py",
                "src.manifest.json",
                "notes/r00000.log",
            ),
        ),
        ("memory", 1, ("previous-owner.txt",)),
        ("memory", 2, ("previous-owner.txt", "notes/r00000.log", "notes/r00001.log")),
        ("memory", 1, (".shared",)),
    ],
    ids=["run", "memory", "memory-2-ranks", "memory-marker-only"],
)
def test_a_run_or_role_directory_that_holds_files_is_refused_and_kept(
    where: str,
    world: int,
    names: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setup fails on every rank when a run or role directory already holds files,
    and teardown leaves those files as they were."""
    target = tmp_path / "target"
    target.mkdir()
    params: dict[str, object] = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
    }
    base = target
    if where == "memory":
        mem = tmp_path / "mem"
        mem.mkdir()
        params["memory_target"] = str(mem)
        base = mem
    root = base / "prism-agent" / TAKEN_RUN
    planted = {name: b"theirs\n" for name in names}
    for name, contents in planted.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, world, monkeypatch)
    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        files_in_root(root),
        sorted(os.listdir(target)),
    ) == (
        [2] * world,
        "failed",
        {
            "kind": "context_conflict",
            "message": (
                f"agent.session will not use {root}, "
                "which already holds files that this run did not write"
            ),
            "rank": 0,
            "capability": None,
        },
        "done",
        planted,
        ["out", "prism-agent"] if where == "run" else ["out"],
    )


@pytest.mark.parametrize(
    ("external_source", "planted"),
    [
        (True, {}),
        (True, {"source.tar": b"their archive\n"}),
        (
            False,
            {
                "source.tar": b"their archive\n",
                "src/theirs.py": b"# theirs\n",
                "src.manifest.json": b"their manifest\n",
            },
        ),
    ],
    ids=["empty-target", "source-tar", "source-tar-and-tree"],
)
def test_rank_zero_checks_its_run_directory_when_another_rank_does_setup(
    external_source: bool,
    planted: dict[str, bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When rank 1 runs setup, rank 0 refuses an occupied run directory and
    leaves an empty target clean."""
    t0, t1, workspace = (tmp_path / name for name in ("t0", "t1", "w"))
    for target in (t0, t1, workspace):
        target.mkdir()
    root = t0 / "prism-agent" / TAKEN_RUN
    for name, contents in planted.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "setup_rank": 1,
        "workspace_target": str(workspace),
        "memory_target": str(workspace),
    }
    if external_source:
        params["source_dir"] = str(tmp_path / "source")
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        return runner.run_job(
            "agent.session",
            "${TGT}",
            params,
            out,
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": "2",
                "PRISM_LOCAL_RANK": str(rank),
                "PRISM_LOCAL_WORLD_SIZE": "2",
                "PRISM_RDZV": rdzv,
                "TGT": str((t0, t1)[rank]),
            },
        )

    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes = run_rank_threads(2, rank_main)
    record = json.loads((out / f"{TAKEN_RUN}.json").read_text())

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(t0),
        files_in_root(root),
    ) == (
        (
            {0: 2, 1: 2},
            "failed",
            {
                "kind": "context_conflict",
                "message": (
                    f"agent.session will not use {root}, "
                    "which already holds files that this run did not write"
                ),
                "rank": 0,
                "capability": None,
            },
            "done",
            ["prism-agent"],
            planted,
        )
        if planted
        else ({0: 0, 1: 0}, "ok", None, "done", [], {})
    )


@pytest.mark.parametrize(
    "found",
    [None, "target", "mem"],
    ids=["made", "run-found-empty", "memory-found-empty"],
)
def test_a_run_removes_the_directories_it_made_or_found_empty(
    found: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown removes run and role directories that setup makes or finds empty."""
    target = tmp_path / "target"
    mem = tmp_path / "mem"
    target.mkdir()
    mem.mkdir()
    if found is not None:
        (tmp_path / found / "prism-agent" / TAKEN_RUN).mkdir(parents=True)
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
        "memory_target": str(mem),
    }

    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 1, monkeypatch)

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(target),
        os.listdir(mem),
    ) == ([0], "ok", None, "done", ["out"], [])


def test_a_failed_listing_of_a_directory_found_at_setup_fails_the_run_and_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing error fails setup and leaves the directory in place."""
    target = tmp_path / "target"
    run_dir = target / "prism-agent" / TAKEN_RUN
    run_dir.mkdir(parents=True)
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
    }
    real_scandir = os.scandir
    fired = 0

    def scandir(
        path: str | os.PathLike[str] | int | None = None,
    ) -> Iterator[os.DirEntry[str]]:
        nonlocal fired
        if not fired and isinstance(path, (str, os.PathLike)) and Path(path) == run_dir:
            fired += 1
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 1, monkeypatch)

    assert (
        codes,
        record["error"],
        record["teardown"],
        os.listdir(run_dir) if run_dir.is_dir() else None,
        fired,
    ) == (
        [4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{run_dir}'",
            "rank": 0,
            "capability": None,
        },
        "done",
        [],
        1,
    )


def run_with_taken_role(
    target: Path,
    monkeypatch: pytest.MonkeyPatch,
    role_target: str,
    peer_reads: int,
    planted: list[tuple[str, bytes | None]],
) -> tuple[Path, list[int], dict[str, Any]]:
    """Run two rank processes with separate role targets and plant entries for rank 1."""
    tmp_path = target.parent
    target.mkdir()
    (tmp_path / "role0").mkdir()
    root = tmp_path / "role1" / "prism-agent" / TAKEN_RUN
    for relative, contents in planted:
        path = root / relative
        if contents is None:
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "peer_reads": peer_reads,
        role_target: "${ROLE}",
    }

    def ranks(world: int, rank_main: Callable[[int, str], int]) -> dict[int, int]:
        def run(rank: int, rdzv: str) -> int:
            os.environ["ROLE"] = str(tmp_path / f"role{rank}")
            return rank_main(rank, rdzv)

        return run_process_ranks(world, run)

    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks(
        "agent.session", target, params, 2, monkeypatch, ranks=ranks
    )
    return root, codes, record


def role_entries(root: Path) -> list[tuple[str, bytes | None]]:
    """Return sorted relative paths with the bytes of each file and None for directories."""
    return sorted(
        (str(path.relative_to(root)), None if path.is_dir() else path.read_bytes())
        for path in root.rglob("*")
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("role_target", "planted"),
    [
        ("memory_target", [("previous-owner.txt", b"theirs\n")]),
        (
            "memory_target",
            [
                ("notes", None),
                ("notes/r00001.log", b"theirs\n"),
                ("previous-owner.txt", b"theirs\n"),
            ],
        ),
        (
            "workspace_target",
            [
                ("previous-owner.txt", b"theirs\n"),
                ("rank1", None),
                ("rank1/ws", None),
                ("rank1/ws/theirs.py", b"theirs\n"),
            ],
        ),
    ],
    ids=["memory", "memory-with-note", "workspace-with-tree"],
)
def test_a_role_directory_that_holds_files_on_another_rank_is_refused_and_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role_target: str,
    planted: list[tuple[str, bytes | None]],
) -> None:
    """Rank 1 refuses its occupied role directory and leaves its entries intact.
    This test runs rank processes because thread ranks share one os.environ."""
    target = tmp_path / "target"
    root, codes, record = run_with_taken_role(
        target, monkeypatch, role_target, 0, planted
    )

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        role_entries(root),
        os.listdir(tmp_path / "role0"),
        sorted(os.listdir(target)),
    ) == (
        [2, 2],
        "failed",
        {
            "kind": "context_conflict",
            "message": (
                f"agent.session will not use {root}, "
                "which already holds files that this run did not write"
            ),
            "rank": 1,
            "capability": None,
        },
        "done",
        planted,
        [],
        ["out"],
    )


@pytest.mark.integration
def test_a_run_refused_for_a_missing_marker_keeps_another_ranks_role_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing marker fails the run and preserves rank 1's files.
    This test runs rank processes because thread ranks share one os.environ."""
    target = tmp_path / "target"
    planted = [
        ("notes", None),
        ("notes/r00001.log", b"theirs\n"),
        ("previous-owner.txt", b"theirs\n"),
    ]
    root, codes, record = run_with_taken_role(
        target, monkeypatch, "memory_target", 1, planted
    )

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        role_entries(root),
        os.listdir(tmp_path / "role0"),
        sorted(os.listdir(target)),
    ) == (
        [2, 2],
        "failed",
        {
            "kind": "context_conflict",
            "message": (
                "peer_reads > 0 needs one memory_target directory on every rank; "
                f"rank 1 does not see {root}/.shared"
            ),
            "rank": 0,
            "capability": None,
        },
        "done",
        planted,
        [],
        ["out"],
    )


def fail_root_mkdir(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    error: int,
    *,
    after_create: bool = False,
) -> Callable[[], int]:
    """Fail mkdir of root before or after creating it and return the fault count reader."""
    real_mkdir = os.mkdir
    fired = 0

    def mkdir(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal fired
        if os.fsdecode(path) == str(root):
            if after_create:
                real_mkdir(path, mode, dir_fd=dir_fd)
            fired += 1
            raise OSError(error, os.strerror(error), str(root))
        real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", mkdir)
    return lambda: fired


@pytest.mark.parametrize("where", ["run", "memory"])
def test_a_failed_mkdir_keeps_a_directory_that_already_held_files(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mkdir error leaves an occupied directory in place."""
    target, mem = tmp_path / "target", tmp_path / "mem"
    target.mkdir()
    mem.mkdir()
    params: dict[str, object] = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
    }
    if where == "memory":
        params["memory_target"] = str(mem)
    root = (mem if where == "memory" else target) / "prism-agent" / TAKEN_RUN
    root.mkdir(parents=True)
    (root / "previous-owner.txt").write_bytes(b"theirs\n")
    fired = fail_root_mkdir(monkeypatch, root, errno.EIO)
    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 1, monkeypatch)

    assert (
        codes,
        record["error"],
        record["teardown"],
        os.listdir(root) if root.is_dir() else None,
        fired(),
    ) == (
        [4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{root}'",
            "rank": 0,
            "capability": None,
        },
        "done",
        ["previous-owner.txt"],
        1,
    )


@pytest.mark.parametrize("where", ["run", "memory"])
def test_a_failed_mkdir_that_made_no_directory_leaves_no_prism_agent_directory(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown removes the empty parent of a root whose mkdir failed."""
    target, mem = tmp_path / "target", tmp_path / "mem"
    target.mkdir()
    mem.mkdir()
    params: dict[str, object] = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
    }
    if where == "memory":
        params["memory_target"] = str(mem)
    root = (mem if where == "memory" else target) / "prism-agent" / TAKEN_RUN
    fired = fail_root_mkdir(monkeypatch, root, errno.ENOSPC)
    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 1, monkeypatch)

    assert (
        codes,
        record["error"],
        record["teardown"],
        os.listdir(target),
        os.listdir(mem),
        fired(),
    ) == (
        [4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 28] No space left on device: '{root}'",
            "rank": 0,
            "capability": None,
        },
        "done",
        ["out"],
        [],
        1,
    )


def test_a_failed_mkdir_and_the_listing_that_follows_are_both_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed mkdir and listing leave the root in place and both errors in the record."""
    target, mem = tmp_path / "target", tmp_path / "mem"
    target.mkdir()
    mem.mkdir()
    root = mem / "prism-agent" / TAKEN_RUN
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
        "memory_target": str(mem),
    }
    mkdir_faults = fail_root_mkdir(monkeypatch, root, errno.EIO, after_create=True)
    real_scandir = os.scandir
    listing_failed = False

    def scandir(
        path: str | os.PathLike[str] | int | None = None,
    ) -> Iterator[os.DirEntry[str]]:
        nonlocal listing_failed
        if mkdir_faults() and not listing_failed and str(path) == str(root):
            listing_failed = True
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), str(root))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 1, monkeypatch)

    assert (
        codes,
        record["error"],
        record["teardown"],
        os.listdir(root) if root.is_dir() else None,
        listing_failed,
    ) == (
        [4],
        {
            "kind": "scenario_error",
            "message": (
                f"[Errno 5] Input/output error: '{root}'; "
                f"[Errno 116] Stale file handle: '{root}'"
            ),
            "rank": 0,
            "capability": None,
        },
        "done",
        [],
        True,
    )


@pytest.mark.parametrize(
    ("made_root", "error", "mkdir_words"),
    [
        (False, errno.ENOSPC, "[Errno 28] No space left on device"),
        (True, errno.EIO, "[Errno 5] Input/output error"),
    ],
    ids=["no-root", "made-root"],
)
@pytest.mark.parametrize("cleanup_errors", ["fail", "count"])
def test_a_parent_that_teardown_cannot_remove_is_named(
    made_root: bool,
    error: int,
    mkdir_words: str,
    cleanup_errors: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Teardown tries the parent rmdir once and reports its failure under either policy."""
    target, mem = tmp_path / "target", tmp_path / "mem"
    target.mkdir()
    mem.mkdir()
    parent = mem / "prism-agent"
    root = parent / TAKEN_RUN
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
        "memory_target": str(mem),
        "cleanup": True,
        "cleanup_errors": cleanup_errors,
    }
    fail_root_mkdir(monkeypatch, root, error, after_create=made_root)
    real_rmdir = os.rmdir
    fired = 0

    def rmdir(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal fired
        if os.fsdecode(path) == str(parent):
            fired += 1
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(parent))
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 1, monkeypatch)

    message = f"{mkdir_words}: '{root}'"
    detail = f"[Errno 5] Input/output error: '{parent}'"
    left = [
        line for line in capfd.readouterr().err.splitlines() if "teardown left" in line
    ]
    expected_left: list[str] = []
    teardown = "failed"
    if cleanup_errors == "fail":
        message += f"; rank 0 also failed, io_error: cannot remove {parent}: {detail}"
    else:
        teardown = "done"
        expected_left = [f"prism: rank 0 teardown left {parent}: {detail}"]

    assert (
        codes,
        record["error"],
        record["teardown"],
        os.listdir(mem),
        os.listdir(parent) if parent.is_dir() else None,
        fired,
        left,
    ) == (
        [4],
        {"kind": "scenario_error", "message": message, "rank": 0, "capability": None},
        teardown,
        ["prism-agent"],
        [],
        1,
        expected_left,
    )


def test_a_failed_listing_on_another_rank_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing error on rank 1 fails both ranks, and the setup rank's teardown
    removes the run directory it made."""
    target = tmp_path / "target"
    target.mkdir()
    run_dir = target / "prism-agent" / TAKEN_RUN
    params = {
        **PARAMS,
        **TWO_FILES,
        "total_bytes": 1024,
        "iterations": 1,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "peer_reads": 0,
    }
    real_scandir = os.scandir
    fired = 0

    def scandir(
        path: str | os.PathLike[str] | int | None = None,
    ) -> Iterator[os.DirEntry[str]]:
        nonlocal fired
        if (
            not fired
            and threading.current_thread().name == "rank1"
            and isinstance(path, (str, os.PathLike))
            and Path(path) == run_dir
        ):
            fired += 1
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(run_dir))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(runner, "new_run_id", lambda name: TAKEN_RUN)
    codes, record = run_ranks("agent.session", target, params, 2, monkeypatch)

    assert (
        codes,
        record["error"],
        record["teardown"],
        sorted(os.listdir(target)),
        fired,
    ) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{run_dir}'",
            "rank": 1,
            "capability": None,
        },
        "done",
        ["out"],
        1,
    )


def test_teardown_unlinks_owned_files_past_five_digits(
    tmp_path: Path, in_step_order: StepOrder
) -> None:
    """Rank 100000 unlinks its own note, `r100000.log`. Rank 0 goes last and takes
    the remaining files, including `r0100000.log`, which names no agent."""
    params = AgentSessionParams.model_validate(
        {**PARAMS, **TWO_FILES, "keep": False, "share": "dir"}
    )
    # One rank per node, so the rank's memory share is not the node's over 100001.
    ranks = in_step_order(
        [
            functools.partial(set_up, tmp_path, params, r, 100001, alone=True)
            for r in (0, 99999, 100000)
        ]
    )
    run = tmp_path / "prism-agent" / "r1"
    planted = [
        "shared/ws/d0000/a99999-f00000000",
        "shared/ws/d0000/.p-a99999-0",
        "shared/ws/d0000/a100000-f00000000",
        "shared/ws/d0000/.p-a100000-0.r",
        "shared/ws/d0000/.p-append-a100000",
        "shared/ws/d0000/.p-edit.tmp.a100000-1",
        "shared/ws/d0000/f00000001.tmp.100000",
        "shared/ws/d0000/a000001-f00000000",
        "shared/ws/d0000/f00000001.tmp.0100000",
        "notes/r0100000.log",
    ]
    for rel in planted:
        (run / rel).touch()

    def files() -> set[str]:
        return {str(p.relative_to(run)) for p in run.rglob("*") if not p.is_dir()}

    unlinked = {}
    for r in (1, 2, 0):
        scenario, ctx = ranks[r]
        scenario.release(ctx, params)
        before = files()
        scenario.teardown(ctx, params)
        unlinked[ctx.rank.rank] = sorted(before - files())

    assert unlinked == {
        0: sorted(
            [
                ".shared",
                "notes/r00000.log",
                "src.manifest.json",
                "src/d0000/f00000000",
                "src/d0000/f00000001",
                *planted,
            ]
        ),
        99999: ["notes/r99999.log"],
        100000: ["notes/r100000.log"],
    }
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize(
    ("replays", "raised"),
    [
        pytest.param(
            {
                "prism-agent/r1/notes/r00002.log": errno.ENOENT,
                "prism-agent/r1/rank2/ws/d0000/f00000000": errno.ENOENT,
                "prism-agent/r1/src/d0000/f00000000": errno.ENOENT,
            },
            None,
            id="enoent",
        ),
        pytest.param({"prism-agent/r1": errno.ESTALE}, None, id="estale"),
        pytest.param(
            {"prism-agent/r1/notes/r00002.log": errno.EACCES},
            PermissionError,
            id="eacces",
        ),
    ],
)
def test_teardown_converges_when_nfs_replays_a_remove(
    replays: dict[str, int],
    raised: type[OSError] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_step_order: StepOrder,
) -> None:
    """An NFSv3 REMOVE or RMDIR retried after a lost reply removes the name and then
    reports an error, here ENOENT for rank 1's own note, a file in its agent 2's
    tree, and a file in rank 0's source tree, or ESTALE for the run directory.
    Rank 0 still removes the empty parent. An EACCES from rank 1's own unlink
    still raises."""
    two = {**TWO_FILES, "agents_per_rank": 2, "keep": False, "share": "tree"}
    params = AgentSessionParams.model_validate({**PARAMS, **two})
    (scenario0, ctx0), (scenario1, ctx1) = in_step_order(
        [functools.partial(set_up, tmp_path, params, r, 2) for r in range(2)]
    )
    run = tmp_path / "prism-agent" / "r1"
    shutil.copytree(run / "src", run / "rank2" / "ws")
    scenario0.release(ctx0, params)
    scenario1.release(ctx1, params)

    def replayed(remove: Callable[..., None]) -> Callable[..., None]:
        def replay(path: str, *, dir_fd: int | None = None) -> None:
            remove(path, dir_fd=dir_fd)
            if dir_fd is not None:
                # `shutil.rmtree` removes a name in an open directory, so a teardown
                # that went back to it still meets the replays.
                path = f"{os.readlink(f'/proc/self/fd/{dir_fd}')}/{path}"
            if (err := replays.get(os.path.relpath(path, tmp_path))) is not None:
                raise OSError(err, os.strerror(err), path)

        return replay

    monkeypatch.setattr(os, "unlink", replayed(os.unlink))
    monkeypatch.setattr(os, "rmdir", replayed(os.rmdir))
    if raised is None:
        scenario1.teardown(ctx1, params)
    else:
        with pytest.raises(raised):
            scenario1.teardown(ctx1, params)
    scenario0.teardown(ctx0, params)
    assert os.listdir(tmp_path) == []


def test_teardown_removes_notes_a_listing_leaves_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank removes its own note by name, even where a listing of the notes
    would skip it. Rank 1 holds the unlink of its own note, so a removal of the run
    directory that did not wait for every rank's own removals would take that note
    first."""
    hold_s = 0.3
    params = {**PARAMS, "keep": False, "share": "private", "agents_per_rank": 1}
    touched = threading.Event()
    removed_by: dict[str, str] = {}
    real_scandir, real_listdir, real_unlink = os.scandir, os.listdir, os.unlink

    def notes_listing(path: Any) -> PositionalReaddir | None:
        notes = "" if path is None or isinstance(path, int) else os.fsdecode(path)
        if not notes.endswith("/notes") or threading.current_thread().name != "rank2":
            return None

        def between() -> None:
            touched.set()
            deadline = time.monotonic() + HANG_S
            while os.path.exists(f"{notes}/r00000.log"):
                assert time.monotonic() < deadline, "rank 0 kept its note"
                time.sleep(0.001)

        return PositionalReaddir(notes, 2, between)

    def scandir(path: Any = None) -> Any:
        listing = notes_listing(path)
        return real_scandir(path) if listing is None else listing

    def listdir(path: Any = None) -> Any:
        if (listing := notes_listing(path)) is not None:
            return [entry.name for entry in listing]
        return real_listdir(path)

    def unlink(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        decoded = os.fsdecode(path)
        note = "/notes/r" in decoded
        name = os.path.basename(decoded)
        rank = threading.current_thread().name
        if note and rank != "rank2":
            assert touched.wait(HANG_S), "rank 2 never listed or removed its note"
            if rank == "rank1" and name == "r00001.log":
                time.sleep(hold_s)
        real_unlink(path, dir_fd=dir_fd)
        if note:
            removed_by[name] = rank
            if rank == "rank2":
                touched.set()

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "listdir", listdir)
    monkeypatch.setattr(os, "unlink", unlink)
    codes, record = run_ranks("agent.session", tmp_path, params, 3, monkeypatch)

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        sorted(os.listdir(tmp_path)),
        removed_by,
    ) == (
        [0, 0, 0],
        "ok",
        None,
        "done",
        ["out"],
        {"r00000.log": "rank0", "r00001.log": "rank1", "r00002.log": "rank2"},
    )


@pytest.mark.parametrize("errors", ["fail", "count"])
def test_teardown_meets_every_rank_after_its_own_note_unlink_fails(
    errors: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO on rank 1's note unlink ends both ranks with its error. Teardown
    still removes the run directory under both cleanup error policies."""
    params = {
        **PARAMS,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "cleanup": errors == "count",
        "cleanup_errors": errors,
    }
    real_unlink = os.unlink

    def unlink(path: Any, *, dir_fd: int | None = None) -> None:
        rank = threading.current_thread().name
        if rank == "rank1" and os.fsdecode(path).endswith("/notes/r00001.log"):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)
    codes, record = run_ranks("agent.session", tmp_path, params, 2, monkeypatch)

    note = tmp_path / "prism-agent" / record["run_id"] / "notes" / "r00001.log"
    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(tmp_path),
    ) == (
        [4, 4],
        "failed",
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{note}'",
            "rank": 1,
            "capability": None,
        },
        "failed",
        ["out"],
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize("errors", ["fail", "count"], ids=["fail", "count"])
@pytest.mark.parametrize("where", ["run", "memory"], ids=["run", "memory"])
def test_teardown_fails_on_an_entry_it_cannot_remove(
    errors: str,
    where: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Rank 0 reports the failed removal of the run directory it created.
    Rank 1 reports the failed removal of the memory root it created."""
    params = {
        **PARAMS,
        "keep": False,
        "share": "private",
        "agents_per_rank": 1,
        "cleanup": True,
        "cleanup_errors": errors,
    }
    creator, root_target = 0, tmp_path
    if where == "memory":
        creator, root_target = 1, tmp_path / "memory"
        root_target.mkdir()
        params.update(setup_rank=creator, memory_target=str(root_target))
    real_release = AgentSession.release
    ro: Path | None = None

    def release(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        nonlocal ro
        real_release(self, ctx, params)
        if ctx.rank.rank == creator:
            ro = root_target / "prism-agent" / ctx.run_id / "ro"
            ro.mkdir()
            (ro / "f").touch()
            ro.chmod(0o500)

    monkeypatch.setattr(AgentSession, "release", release)
    try:
        codes, record = run_ranks("agent.session", tmp_path, params, 2, monkeypatch)
    finally:
        if ro is not None and ro.exists():
            ro.chmod(0o700)

    run = root_target / "prism-agent" / record["run_id"]
    words = f"[Errno 13] Permission denied: '{run}/ro/f'"
    stderr = capfd.readouterr().err
    left = [line for line in stderr.splitlines() if "teardown left" in line]
    result = (codes, record["status"], record["error"], record["teardown"])
    if errors == "fail":
        assert result == (
            [4, 4],
            "failed",
            {
                "kind": "io_error",
                "message": f"cannot remove {run}: {words}",
                "rank": creator,
                "capability": None,
            },
            "failed",
        )
        assert left == []
    else:
        assert result == ([0, 0], "ok", None, "done")
        assert left == [f"prism: rank {creator} teardown left {run}: {words}"]


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(1, id="rank1"),
        # Rank 0 makes no marker, so rank 1 sees a conflict; rank 0 still raises its
        # own failure, and the record keeps the lowest rank's error.
        pytest.param(0, id="rank0-and-conflict"),
    ],
)
def test_refused_worktree_builds_nothing(
    failing: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank whose role template fails to expand stops rank 0 from adding every
    agent's worktree under its own workspace root, which that rank's teardown would
    never remove."""
    role_roots = agent._role_roots

    # Private: thread ranks share `os.environ`, from which every rank expands its
    # templates, so only a patch makes one rank's expansion fail.
    def fail_one(ctx: RunContext, params: AgentSessionParams) -> Any:
        if ctx.rank.rank == failing:
            raise UsageError(ErrorKind.USAGE, f"target w{failing} is not a directory")
        return role_roots(ctx, params)

    monkeypatch.setattr(agent, "_role_roots", fail_one)
    ws = tmp_path / "ws"
    ws.mkdir()
    extra = {"keep": False, **GIT, "workspace_target": str(ws)}

    codes, record = run_thread_ranks(2, tmp_path, extra)

    assert (codes, record["error"]) == (
        {0: 2, 1: 2},
        {
            "kind": "usage",
            "message": f"target w{failing} is not a directory",
            "rank": failing,
            "capability": None,
        },
    )
    assert (os.listdir(tmp_path / "target"), os.listdir(ws)) == ([], [])


@pytest.mark.parametrize(
    ("n", "node_local"),
    [pytest.param(2, False, marks=pytest.mark.integration), (2, True), (4, True)],
    ids=["shared", "node-local", "node-local-2-per-node"],
)
def test_private_probes_need_the_peer_workspace(
    n: int, node_local: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On two nodes each agent's private probes act on the workspace of the same
    local rank on the other node, so a workspace root that only its own node sees
    stops the run in setup with exit 2, before startup, and leaves nothing. Its
    `shared` case runs agent.session on thread ranks and took 1.5 s or more in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    role_roots = agent._role_roots

    # Thread ranks share `os.environ`, so only a patch gives each its own root.
    def per_node(ctx: RunContext, params: AgentSessionParams) -> Any:
        roots = role_roots(ctx, params)
        node = tmp_path / f"node{ctx.rank.rank // (n // 2)}"
        return roots._replace(workspace=f"{node}/prism-agent/{ctx.run_id}")

    if node_local:
        monkeypatch.setattr(agent, "_role_roots", per_node)
    for node in ("node0", "node1"):
        (tmp_path / node).mkdir()
    extra = {"keep": False, "probes": ["stat"]}

    codes, record = run_thread_ranks(n, tmp_path, extra, nodes=2)

    if not node_local:
        assert (codes, [p["name"] for p in record["phases"]]) == (
            {0: 0, 1: 0},
            ["startup", "steady", "op-stat"],
        )
        return
    peer = n // 2
    marker = tmp_path / "node0" / "prism-agent" / f".{record['run_id']}.rank{peer}"
    assert (codes, record["phases"], record["error"]) == (
        dict.fromkeys(range(n), 2),
        [],
        {
            "kind": "context_conflict",
            "message": "probes with share=private need one workspace_target directory "
            f"on rank 0 and rank {peer}, whose agents' files they act on; rank 0 does "
            f"not see {marker}",
            "rank": 0,
            "capability": None,
        },
    )
    assert [os.listdir(tmp_path / n) for n in ("target", "node0", "node1")] == [[]] * 3


def test_node_local_target_on_two_nodes_names_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On two nodes with the target on each node's own disk, rank 1 does not see the
    source tree that rank 0 built, so setup stops with exit 2 and kind
    `context_conflict` naming the tree, not a missing manifest, and leaves
    nothing."""
    run_dir = agent._run_dir

    # Thread ranks share one filesystem, so only a patch gives each node its own.
    def per_node(ctx: RunContext) -> str:
        return run_dir(ctx).replace(
            f"{tmp_path}/target", f"{tmp_path}/node{ctx.rank.rank}"
        )

    monkeypatch.setattr(agent, "_run_dir", per_node)
    for node in ("node0", "node1"):
        (tmp_path / node).mkdir()

    codes, record = run_thread_ranks(2, tmp_path, {"keep": False}, nodes=2)

    tree = tmp_path / "node1" / "prism-agent" / record["run_id"] / "src"
    assert (codes, record["phases"], record["error"]) == (
        {0: 2, 1: 2},
        [],
        {
            "kind": "context_conflict",
            "message": "agent.session needs one --target directory that every node "
            f"sees, because rank 0 builds the source tree there; rank 1 does not see "
            f"{tree}. Run a job on node-local disk on 1 node",
            "rank": 1,
            "capability": None,
        },
    )
    assert [os.listdir(tmp_path / n) for n in ("target", "node0", "node1")] == [[]] * 3


def refuse_reflink(monkeypatch: pytest.MonkeyPatch) -> None:
    # FICLONE fails with EOPNOTSUPP, as on ext4 and tmpfs.
    def refuse(src: str, dst: str, method: str, buf: AlignedBuffer) -> Any:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported", dst)

    monkeypatch.setattr(workflow, "copy_file", refuse)


def refuse_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    # An NFS mount whose counters show no COPY op, as when the server lacks COPY.
    monkeypatch.setattr(workflow, "read_nfs_ops", lambda path: {})


@pytest.mark.parametrize(
    ("method", "plant", "message", "capability"),
    [
        pytest.param(
            "reflink",
            refuse_reflink,
            "reflink not supported on {}",
            "reflink",
            id="reflink",
        ),
        pytest.param(
            "copy_file_range",
            refuse_offload,
            "server-side copy not offloaded",
            "copy_offload",
            id="offload",
            marks=needs_copy_file_range,
        ),
    ],
)
def test_start_method_refused(
    method: str,
    plant: Callable[[pytest.MonkeyPatch], None],
    message: str,
    capability: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setup probes the start method, so a filesystem without it skips the run with
    exit 3 before startup and leaves nothing."""
    plant(monkeypatch)

    s = run_session(tmp_path, {"keep": False, "start_method": method})

    record = s.record
    assert (s.code, record["status"], record["error"]) == (
        3,
        "skipped",
        {
            "kind": "missing_dependency",
            "message": message.format(record["target"]["fs_type"]),
            "rank": 0,
            "capability": capability,
        },
    )
    assert os.listdir(tmp_path / "target") == []


@needs_copy_file_range
@pytest.mark.parametrize("two_filesystems", [False, True], ids=["one-fs", "two-fs"])
def test_offload_probes_the_workspace_route(
    two_filesystems: bool, tmp_path: Path, shm: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`copy_file_range` startup copies from the source tree on `--target` into the
    workspaces, so setup checks offload on that route: an NFS workspace whose server
    lacks COPY skips the run with exit 3, though `--target` is local."""
    ws = shm if two_filesystems else tmp_path / "ws"
    ws.mkdir(exist_ok=True)

    def nfs_workspace(path: str) -> dict[str, Any] | None:
        # The workspace is an NFS mount whose counters show no COPY op.
        return {} if path.startswith(str(ws)) else None

    monkeypatch.setattr(workflow, "read_nfs_ops", nfs_workspace)
    extra = {"keep": False, "start_method": "copy_file_range"}

    s = run_session(tmp_path, {**extra, "workspace_target": str(ws)})

    message = "server-side copy not offloaded"
    if two_filesystems:
        dest = ws / "prism-agent" / s.record["run_id"] / "rank0"
        message += (
            f": {s.run}/src and {dest} are on two filesystems, and the offload probe "
            "checks one"
        )
    assert (s.code, s.record["error"]) == (
        3,
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": "copy_offload",
        },
    )
    assert (os.listdir(tmp_path / "target"), os.listdir(ws)) == ([], [])


def test_untar_start_without_tarfile_data_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python whose `tarfile` lacks the `data` filter, as CPython before 3.10.12
    and 3.11.4, skips a `start_method=untar` run in setup, with exit 3 and kind
    `missing_dependency` naming the floor, before any phase."""
    monkeypatch.delattr(tarfile, "data_filter")
    monkeypatch.setattr(platform, "python_version", lambda: "3.10.11")

    s = run_session(tmp_path, {"keep": False, **UNTAR})

    message = (
        "tarfile has no data extraction filter in Python 3.10.11; "
        "use Python 3.10.12, 3.11.4, or later (PEP 706)"
    )
    assert (s.code, s.record["status"], s.record["phases"], s.record["error"]) == (
        3,
        "skipped",
        [],
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": None,
        },
    )
    assert os.listdir(tmp_path / "target") == []


@pytest.mark.parametrize("route", ["one-fs", "nfs", "two-fs"])
def test_copy_file_range_missing_from_python(
    route: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Python built without `os.copy_file_range` skips a `copy_file_range` run in
    setup, with exit 3 and kind `missing_dependency`, before the route check, which
    would call it on NFS and between two filesystems."""
    monkeypatch.delattr(os, "copy_file_range", raising=False)
    ws = request.getfixturevalue("shm") if route == "two-fs" else tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    if route == "nfs":
        refuse_offload(monkeypatch)
    extra = {"keep": False, "start_method": "copy_file_range"}

    s = run_session(tmp_path, {**extra, "workspace_target": str(ws)})

    message = "copy_file_range is not in this Python build (os.copy_file_range)"
    assert (s.code, s.record["status"], s.record["phases"], s.record["error"]) == (
        3,
        "skipped",
        [],
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": "copy_file_range",
        },
    )
    assert (os.listdir(tmp_path / "target"), os.listdir(ws)) == ([], [])


@needs_copy_file_range
@pytest.mark.parametrize(
    ("fail", "code", "left"),
    [(errno.EXDEV, 3, []), (None, 0, ["ws"])],
    ids=["exdev", "supported"],
)
def test_offload_probes_a_local_cross_device_route(
    fail: int | None,
    code: int,
    left: list[str],
    tmp_path: Path,
    shm: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off NFS, setup copies one byte of the tree into a workspace on another
    filesystem and removes it, so a route where `copy_file_range` gives EXDEV skips
    the run with exit 3 before startup, and a route where it works runs."""

    def copy(src: int, dst: int, count: int, *_: Any) -> int:
        if fail is not None:
            raise OSError(fail, os.strerror(fail))
        return os.write(dst, os.read(src, count))

    monkeypatch.setattr(os, "copy_file_range", copy)
    extra = {"start_method": "copy_file_range", "workspace_target": str(shm)}

    s = run_session(tmp_path, extra)

    dest = shm / "prism-agent" / s.record["run_id"] / "rank0"
    message = f"copy_file_range from {s.run}/src to {dest} gave EXDEV"
    error = {
        "kind": "missing_dependency",
        "message": message,
        "rank": 0,
        "capability": "copy_file_range",
    }
    assert (s.code, s.record["error"]) == (code, error if fail else None)
    assert os.listdir(dest) == left


@pytest.mark.parametrize(
    ("method", "capability"), [("hardlink", None), ("reflink", "reflink")]
)
def test_cross_device_route_refusal_names_its_capability(
    method: str, capability: str | None, tmp_path: Path, shm: Path
) -> None:
    """A hard link or a clone of the tree into a workspace on another filesystem
    fails with EXDEV, so setup skips the run with exit 3. The record names the
    capability `reflink` for a refused clone and none for a refused hard link."""
    extra = {"start_method": method, "workspace_target": str(shm)}

    s = run_session(tmp_path, extra)

    dest = shm / "prism-agent" / s.record["run_id"] / "rank0"
    assert (s.code, s.record["error"]) == (
        3,
        {
            "kind": "missing_dependency",
            "message": f"{method} from {s.run}/src to {dest} gave EXDEV",
            "rank": 0,
            "capability": capability,
        },
    )


def test_source_dir_reused(tmp_path: Path) -> None:
    """Setup builds `source_dir` only when it is missing, and teardown keeps it."""
    tree = tmp_path / "tree"
    extra = {"source_dir": str(tree), "keep": False}

    codes = [run_session(tmp_path / run, extra).code for run in ("a", "b")]

    assert codes == [0, 0]
    assert sorted(p.name for p in (tree / "d0000").iterdir()) == [
        f"f{k:08d}" for k in range(10)
    ]


@pytest.mark.parametrize(
    ("extra", "phase_files"),
    [
        pytest.param(
            {},
            {"startup": ["src/d0000/f00000000", "src/d0000/f00000001"]},
            id="copy",
        ),
        pytest.param(
            {"start_method": "untar", "episodes": 2, "cleanup": True},
            {"startup-0": ["source.tar"], "startup-1": ["source.tar"]},
            id="untar-episodes",
        ),
        pytest.param(
            {"share": "tree", "probes": ["stat"], "probe_ops": 2},
            {
                "startup": ["shared/ws/d0000/f00000000", "shared/ws/d0000/f00000001"],
                # The two probe ops pick files 0 and 1 under seed 0 (measured, Python
                # 3.12.15).
                "op-stat": ["shared/ws/d0000/f00000000", "shared/ws/d0000/f00000001"],
            },
            id="tree-probes",
        ),
        pytest.param(
            {"share": "tree", "share_group": 1, "agents_per_rank": 2},
            {
                "startup": [
                    f"shared/g{j:05d}/ws/d0000/f{k:08d}" for j in (0, 1) for k in (0, 1)
                ]
            },
            id="tree-groups",
        ),
    ],
)
def test_cache_files(
    extra: dict[str, Any], phase_files: dict[str, list[str]], tmp_path: Path
) -> None:
    """`cache` applies to the shared files a startup op reads and to the probed files,
    which setup names with `ctx.cache_files` because they sit outside the workdir
    when `source_dir` or a role target moves them."""
    params = AgentSessionParams.model_validate({**PARAMS, **TWO_FILES, **extra})
    scenario, ctx = set_up(tmp_path, params)
    scenario.release(ctx, params)
    scenario.teardown(ctx, params)

    run = tmp_path / "prism-agent" / "r1"
    assert ctx.phase_files == {
        phase: [str(run / rel) for rel in paths] for phase, paths in phase_files.items()
    }


@pytest.mark.parametrize(
    ("extra", "rows", "checks"),
    [
        pytest.param(
            {},
            [
                *ONE_AGENT,
                ("op-stat", 1, 0),
                ("op-create", 1, 0),
                ("op-unlink", 1, 0),
                ("op-read", 1, 1000),
                ("op-append", 1, 256),
                # The 10,000-byte tree and the agent's 256-byte append file.
                ("op-grep", 1, 10256),
            ],
            [],
            id="private",
        ),
        pytest.param(
            {"agents_per_rank": 2, "share": "tree"},
            [
                *TWO_AGENTS,
                ("op-stat", 2, 0),
                ("op-create", 2, 0),
                ("op-unlink", 2, 0),
                ("op-read", 2, 2000),
                ("op-append", 2, 512),
                # Two scans of the tree and of the shared append file, which holds
                # both agents' records by then.
                ("op-grep", 2, 21024),
            ],
            [*SHARED_CHECKS, ["append_atomic", True, 2, 0]],
            id="tree",
        ),
    ],
)
def test_probe_phases(
    extra: dict[str, Any],
    rows: list[tuple[str, int, int]],
    checks: list[list[Any]],
    tmp_path: Path,
) -> None:
    s = run_session(tmp_path, {**PROBES, **extra})

    assert s.code == 0, s.record["error"]
    assert s.phases() == rows
    assert s.checks() == checks
    doc = s.raw("op-stat")
    assert (sorted(doc["go_miss_ns"]), len(doc["burst_ns"])) == (
        ["max", "n", "p50", "p99"],
        1,
    )


def test_probe_ops_without_gap(tmp_path: Path) -> None:
    extra = {"probes": ["grep"], "probe_ops": 2, "files_per_dir": 5}

    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    # Each grep scans the owner's whole workspace, two directories of 5 files, not
    # the picked file's directory.
    assert s.phases()[2:] == [("op-grep", 2, 20000)]
    doc = s.raw("op-grep")
    # With no gap only op 0 has a due time, so one go miss and no burst.
    assert (doc["go_miss_ns"]["n"], "burst_ns" in doc) == (1, False)


SRC = {f"src/d0000/f{k:08d}": 1000 for k in range(10)}
SHARED = {f"shared/ws/d0000/f{k:08d}": 1000 for k in range(10)}
UNTAR = {"start_method": "untar"}
SHARE_TREE = {"share": "tree", "edit_files": 0}


@pytest.mark.parametrize(
    ("extra", "synced", "git_syncs"),
    [
        ({**UNTAR, "cache": "cold"}, {"source.tar": 20480, **SRC}, 0),
        ({**UNTAR, "cache": "as-is"}, {"source.tar": 20480}, 0),
        ({**SHARE_TREE, "cache": "cold"}, {**SRC, **SHARED}, 0),
        ({**SHARE_TREE, "cache": "as-is"}, {}, 0),
        pytest.param(
            {**GIT, "cache": "cold"},
            SRC,
            17,
            marks=[needs_git_flushes, pytest.mark.integration],
        ),
        pytest.param({**GIT, "cache": "as-is"}, {}, 0, marks=needs_git_flushes),
    ],
    ids=[
        "untar-cold",
        "untar-as-is",
        "share-tree-cold",
        "share-tree-as-is",
        "git-worktree-cold",
        "git-worktree-as-is",
    ],
)
def test_setup_syncs_what_a_cold_startup_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    synced: dict[str, int],
    git_syncs: int,
) -> None:
    """Setup fsyncs `source.tar`, and under `cold` the source and shared trees and
    what git can sync of `repo.git`, in the writer before close, so the cold drop
    can evict them. Its `git-worktree-cold` case starts git children and took 1.5 s
    or more in each of two local 2-CPU runs, so it runs with the integration tests."""
    under = synced_writes(monkeypatch)
    flushes = git_flushes(monkeypatch, tmp_path / "trace2")
    s = run_session(tmp_path, extra)
    assert (s.code, under(s.run), flushes()) == (0, synced, git_syncs)


@pytest.mark.parametrize(
    ("extra", "root", "files"),
    [
        # The tree, and the agent's renamed create, append file, and edit file.
        pytest.param({}, "rank0/ws", 13, id="private"),
        # The tree, both agents' renamed creates, and the shared append and edit.
        pytest.param(
            {"agents_per_rank": 2, "share": "tree"}, "shared/ws", 14, id="tree"
        ),
    ],
)
def test_grep_inputs_prepared(
    extra: dict[str, Any], root: str, files: int, tmp_path: Path
) -> None:
    """The cache policy of `op-grep`, the last phase, covers every file its scan
    reads: the tree, and the files the earlier probes leave, not just the picked
    file."""
    prepared: list[list[str]] = []

    def record(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        prepared.append(list(paths))
        return prepare(policy, paths, sizes)

    probes = {"probes": ["create", "rename", "append", "edit", "grep"]}

    s = run_session(tmp_path, {**probes, **extra}, prepare_cache=record)

    assert s.code == 0, s.record["error"]
    scanned = sorted(str(p) for p in (s.run / root).rglob("*") if p.is_file())
    assert (len(scanned), sorted(prepared[-1])) == (files, scanned)


@pytest.mark.parametrize(
    ("extra", "name"),
    [
        pytest.param({"probes": ["grep"]}, "ws", id="grep-inputs"),
        pytest.param(GIT, "repo.git", id="git-cache-sources"),
        pytest.param(
            {"agents_per_rank": 2, "share": "tree", "keep": False},
            "shared",
            id="shared-teardown",
        ),
    ],
)
def test_walk_scan_error_fails_the_run(
    extra: dict[str, Any], name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed listing of the grep cache inputs or a git worktree's cache sources
    fails the run. A failed listing during the shared root removal fails teardown
    and names both the root and the directory it could not list."""
    teardown = name == "shared"
    fired = (
        fail_scan(monkeypatch, name, callers=("remove_tree",))
        if teardown
        else fail_scan(monkeypatch, name)
    )
    s = run_session(tmp_path, extra)
    assert fired
    kind = "scenario_error"
    message = f"[Errno 5] planted scan failure: '{fired[0]}'"
    if teardown:
        assert (fired, s.record["teardown"]) == ([str(s.run / "shared")], "failed")
        kind = "io_error"
        message = f"cannot remove {s.run}: {message}"
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": kind,
            "message": message,
            "rank": 0,
            "capability": None,
        },
    )


def test_git_objects_scan_error_fails_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first listing of the hub's `objects`, the walk that records each
    object's digest for verify, fails setup with its storage error once, where a
    shorter walk would leave the objects it missed unchecked."""
    fired = fail_scan(monkeypatch, "objects", once=True)
    s = run_session(tmp_path, GIT)
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] planted scan failure: '{fired[0]}'",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("classes", "moved", "left", "mtime_ns"),
    [
        pytest.param(["stat"], [0], [], 5, id="stat"),
        pytest.param(["lookup"], [0], [], 5, id="lookup"),
        pytest.param(["readdir"], [0], [], 5, id="readdir"),
        pytest.param(["setattr"], [0], [], 1000000000, id="setattr"),
        pytest.param(["create", "rename"], [0, 0], [".p-a00000-0.r"], 5, id="rename"),
        pytest.param(["create", "rename", "unlink"], [0, 0, 0], [], 5, id="unlink"),
        pytest.param(["mkdir"], [0], [".p-d-a00000-0"], 5, id="mkdir"),
        pytest.param(["mkdir", "rmdir"], [0, 0], [], 5, id="rmdir"),
        pytest.param(["read"], [1000], [], 5, id="read"),
        pytest.param(["append"], [256], [".p-append-a00000"], 5, id="append"),
        pytest.param(["edit"], [256], [".p-edit-a00000"], 5, id="edit"),
        pytest.param(["grep"], [1000], [], 5, id="grep"),
    ],
)
def test_probe_op(
    classes: list[OpClass],
    moved: list[int],
    left: list[str],
    mtime_ns: int,
    tmp_path: Path,
) -> None:
    params = AgentSessionParams.model_validate(
        {**PARAMS, "probes": list(get_args(OpClass))}
    )
    f = tmp_path / "f00000000"
    f.write_bytes(b"x" * 1000)
    os.utime(f, ns=(5, 5))
    buf, record = AlignedBuffer(4096), [b"r" * 16, b"r" * 240]

    got = [
        probe_op(cls, str(f), str(tmp_path), 0, 0, buf, record, params, os.close)
        for cls in classes
    ]

    assert got == moved
    assert sorted(os.listdir(tmp_path)) == sorted(["f00000000", *left])
    assert f.stat().st_mtime_ns == mtime_ns


@pytest.mark.parametrize("cls", ["append", "edit"])
def test_probe_op_none_defers_close(cls: OpClass, tmp_path: Path) -> None:
    params = AgentSessionParams.model_validate(
        {**PARAMS, "probes": [cls], "durability": "none"}
    )
    deferred: list[int] = []
    buf = AlignedBuffer(4096)

    moved = probe_op(
        cls, "", str(tmp_path), 0, 0, buf, [b"r" * 256], params, deferred.append
    )

    assert moved == 256
    assert len(deferred) == 1
    assert os.fstat(deferred[0]).st_size == 256
    os.close(deferred[0])


def test_probe_lookup_found(tmp_path: Path) -> None:
    params = AgentSessionParams.model_validate({**PARAMS, "probes": ["lookup"]})
    (tmp_path / ".p-a00000-0-missing").touch()
    buf = AlignedBuffer(4096)

    with pytest.raises(ScenarioError, match="lookup found .*-missing") as err:
        probe_op("lookup", "", str(tmp_path), 0, 0, buf, (), params, os.close)

    assert err.value.kind is ErrorKind.SCENARIO_ERROR


def open_under(root: Path) -> list[str]:
    """Return the files under `root` that this process holds open."""
    links = (
        os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd")
    )
    return [link for link in links if link.startswith(str(root))]


@pytest.mark.parametrize("cls", ["append", "edit"])
def test_probe_write_short(cls: OpClass, tmp_path: Path) -> None:
    """A record that is not `note_size` bytes, as a short write leaves, is an
    `io_error`, and the fd is closed."""
    params = AgentSessionParams.model_validate({**PARAMS, "probes": [cls]})
    buf = AlignedBuffer(4096)

    with pytest.raises(IoError, match="writev moved 100 of 256 bytes") as err:
        probe_op(cls, "", str(tmp_path), 0, 0, buf, [b"r" * 100], params, os.close)

    assert (err.value.kind, open_under(tmp_path)) == (ErrorKind.IO_ERROR, [])


@pytest.mark.parametrize("cls", ["append", "edit"])
def test_probe_write_fsyncs(
    cls: OpClass, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `fsync` an `append` or `edit` probe syncs its whole record, then closes
    the file."""
    params = AgentSessionParams.model_validate(
        {**PARAMS, "probes": [cls], "durability": "fsync"}
    )
    under, buf = synced_writes(monkeypatch), AlignedBuffer(4096)

    probe_op(
        cls, "", str(tmp_path), 0, 0, buf, [b"r" * 16, b"r" * 240], params, os.close
    )

    assert (under(tmp_path), open_under(tmp_path)) == ({f".p-{cls}-a00000": 256}, [])


@pytest.mark.parametrize(
    "cls", [pytest.param("append", marks=pytest.mark.integration), "edit"]
)
def test_probe_records_stay_out_of_the_window(
    cls: OpClass, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Making the records that `append` and `edit` probes write costs no window time.
    With each `_probe_records` call 13 ms long on a fake clock, the phase still lasts
    the 2,020,000 ns deadline margin plus 7 clock reads, and op 0 starts 1 ns late,
    since each clock reading moves the clock 1 ns. Its `append` case runs an
    agent.session job on one rank and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    make = agent._probe_records

    def run(cost_ns: int) -> tuple[int, int]:
        clock = TickingClock()

        def costly(params: AgentSessionParams, g: int) -> list[tuple[bytes, bytes]]:
            clock.advance(cost_ns)
            return make(params, g)

        monkeypatch.setattr(agent, "_probe_records", costly)
        s = run_session(
            tmp_path / str(cost_ns),
            {"probes": [cls], "probe_ops": 2},
            clock=clock,
            sleep=clock.advance,
        )
        assert s.code == 0, s.record["error"]
        wall_ns = s.record["phases"][-1]["wall_ns"]
        return wall_ns, s.raw(f"op-{cls}")["go_miss_ns"]["max"]

    assert [run(0), run(13_000_000)] == [(2_020_007, 1), (2_020_007, 1)]


def test_probe_records_are_stamped(tmp_path: Path) -> None:
    """Each 256-byte record an agent appends is its stamp, 8 bytes of g and 8 of the
    op index, little-endian, then a tail seeded by `seed` and g that all of the
    agent's records share."""
    extra = {"probes": ["append"], "probe_ops": 2, "agents_per_rank": 2, "seed": 7}

    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    files = [s.run / f"rank{g}/ws/d0000/.p-append-a0000{g}" for g in (0, 1)]
    got = [
        (d[:16].hex(), d[256:272].hex(), d[16:20].hex(), d[16:256] == d[272:])
        for d in (f.read_bytes() for f in files)
    ]
    # Tails measured, Python 3.12.15.
    assert got == [
        ("00" * 16, "00" * 8 + "01" + "00" * 7, "08d35336", True),
        ("01" + "00" * 15, "01" + "00" * 7 + "01" + "00" * 7, "6b0eb258", True),
    ]


def rewrite(path: Path, change: Callable[[bytes], bytes]) -> None:
    path.write_bytes(change(path.read_bytes()))


def flip_last(data: bytes) -> bytes:
    return data[:-1] + bytes([data[-1] ^ 0xFF])


PROBE_APPEND = "rank0/ws/d0000/.p-append-a00000"
PROBE_EDIT = "rank0/ws/d0000/.p-edit-a00000"
PROBE_SHARED_EDIT = "shared/ws/d0000/.p-edit"
ON_APPEND = "has another record than probe op {op} appended"
ON_EDIT = "holds another record than probe op 1 renamed there"
ON_SHARED = "holds no whole record that an edit probe renamed there"
PROBE_FILES = [
    pytest.param(
        {"probes": ["append"]},
        lambda run: rewrite(run / PROBE_APPEND, flip_last),
        f"{PROBE_APPEND} {ON_APPEND.format(op=1)}",
        id="private-append-flipped",
    ),
    pytest.param(
        {"probes": ["append"]},
        lambda run: rewrite(run / PROBE_APPEND, lambda d: d + d[:256]),
        f"{PROBE_APPEND} holds 768 bytes, not 2 records of 256",
        id="private-append-duplicated",
    ),
    pytest.param(
        {"probes": ["append"]},
        lambda run: rewrite(run / PROBE_APPEND, lambda d: d[:256]),
        f"{PROBE_APPEND} holds 256 bytes, not 2 records of 256",
        id="private-append-short",
    ),
    pytest.param(
        {"probes": ["append"]},
        lambda run: rewrite(run / PROBE_APPEND, lambda d: d[256:] + d[:256]),
        f"{PROBE_APPEND} {ON_APPEND.format(op=0)}",
        id="private-append-reordered",
    ),
    pytest.param(
        {"probes": ["append"], "agents_per_rank": 2},
        lambda run: shutil.copy(
            run / "rank1/ws/d0000/.p-append-a00001", run / PROBE_APPEND
        ),
        f"{PROBE_APPEND} {ON_APPEND.format(op=0)}",
        id="private-append-another-agents",
    ),
    pytest.param(
        {"probes": ["append"], "agents_per_rank": 2},
        lambda run: shutil.copy(
            run / PROBE_APPEND, run / "rank1/ws/d0000/.p-append-a00001"
        ),
        f"rank1/ws/d0000/.p-append-a00001 {ON_APPEND.format(op=0)}",
        id="private-append-second-agent",
    ),
    # One file per directory puts op 0 in d0000 and op 1 in d0001.
    pytest.param(
        {"probes": ["append"], "files_per_dir": 1},
        lambda run: rewrite(run / "rank0/ws/d0001/.p-append-a00000", flip_last),
        f"rank0/ws/d0001/.p-append-a00000 {ON_APPEND.format(op=1)}",
        id="private-append-second-dir",
    ),
    pytest.param(
        {"probes": ["edit"]},
        lambda run: rewrite(run / PROBE_EDIT, flip_last),
        f"{PROBE_EDIT} {ON_EDIT}",
        id="private-edit-flipped",
    ),
    pytest.param(
        {"probes": ["edit"]},
        lambda run: rewrite(run / PROBE_EDIT, lambda d: d + b"\0"),
        f"{PROBE_EDIT} {ON_EDIT}",
        id="private-edit-trailing",
    ),
    pytest.param(
        {"probes": ["append", "edit"]},
        lambda run: rewrite(
            run / PROBE_EDIT, lambda _: (run / PROBE_APPEND).read_bytes()[:256]
        ),
        f"{PROBE_EDIT} {ON_EDIT}",
        id="private-edit-stale",
    ),
    pytest.param(
        {"probes": ["edit"]},
        lambda run: (run / PROBE_EDIT).unlink(),
        f"{PROBE_EDIT} is missing, probe op 1 renamed its record there",
        id="private-edit-missing",
    ),
    pytest.param(
        {"probes": ["append"]},
        lambda run: (run / PROBE_APPEND).unlink(),
        f"{PROBE_APPEND} is missing, not 2 records of 256",
        id="private-append-missing",
    ),
    pytest.param(
        {"probes": ["append"], "share": "dir"},
        lambda run: rewrite(run / "shared/ws/d0000/.p-append-a00000", flip_last),
        f"shared/ws/d0000/.p-append-a00000 {ON_APPEND.format(op=1)}",
        id="dir-append-flipped",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "dir"},
        lambda run: rewrite(run / "shared/ws/d0000/.p-edit-a00000", flip_last),
        f"shared/ws/d0000/.p-edit-a00000 {ON_EDIT}",
        id="dir-edit-flipped",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "tree"},
        lambda run: rewrite(run / PROBE_SHARED_EDIT, flip_last),
        f"{PROBE_SHARED_EDIT} {ON_SHARED}",
        id="tree-edit-flipped",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "tree", "files_per_dir": 1},
        lambda run: rewrite(run / "shared/ws/d0000/.p-edit", flip_last),
        f"shared/ws/d0000/.p-edit {ON_SHARED}",
        id="tree-edit-first-dir",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "tree", "files_per_dir": 1},
        lambda run: rewrite(run / "shared/ws/d0001/.p-edit", flip_last),
        f"shared/ws/d0001/.p-edit {ON_SHARED}",
        id="tree-edit-second-dir",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "tree"},
        lambda run: (run / PROBE_SHARED_EDIT).unlink(),
        f"{PROBE_SHARED_EDIT} is missing, edit probes renamed records there",
        id="tree-edit-missing",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "tree", "agents_per_rank": 2, "share_group": 1},
        lambda run: shutil.copy(
            run / "shared/g00001/ws/d0000/.p-edit",
            run / "shared/g00000/ws/d0000/.p-edit",
        ),
        f"shared/g00000/ws/d0000/.p-edit {ON_SHARED}",
        id="tree-edit-another-groups",
    ),
    pytest.param(
        {"probes": ["edit"], "share": "file"},
        lambda run: rewrite(run / PROBE_SHARED_EDIT, flip_last),
        f"{PROBE_SHARED_EDIT} {ON_SHARED}",
        id="file-edit-flipped",
    ),
]


@pytest.mark.parametrize(("extra", "plant", "words"), PROBE_FILES)
def test_probe_files_are_verified(
    extra: dict[str, Any],
    plant: Callable[[Path], None],
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify replays the 2 probe ops of each agent and judges the files they
    left: a private append file holds its agent's records in op order, a private
    edit file the last op's record, and a shared edit file, under `tree` or
    `file`, one whole record that an op wrote there. A file that differs, as
    another agent's or group's valid file, a stale, missing, or repeated record,
    a byte after the record, or a flipped byte, fails the run with
    `verify_mismatch` naming it, also when it is the second agent's file or lies
    in the first or the second directory that the ops probed."""
    before_verify(monkeypatch, plant)

    s = run_session(tmp_path, {"probe_ops": 2, **extra})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{s.run}/{words}",
            "rank": 0,
            "capability": None,
        },
    )


def first_of_each_params(cases: Sequence[Any]) -> list[Any]:
    """Return the first case of `cases` for each distinct params it runs with."""
    first: dict[str, Any] = {}
    for case in cases:
        first.setdefault(json.dumps(case.values[0], sort_keys=True), case)
    return list(first.values())


@pytest.mark.parametrize(
    "extra",
    [pytest.param(p.values[0], id=p.id) for p in first_of_each_params(PROBE_FILES)],
)
def test_probe_files_pass_when_whole(extra: dict[str, Any], tmp_path: Path) -> None:
    """The params of each case of `PROBE_FILES`, once each, end ok with no file
    changed."""
    s = run_session(tmp_path, {"probe_ops": 2, **extra})

    assert (s.code, s.record["error"]) == (0, None)


def test_clean_retry_keeps_a_wrong_probe_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planned job whose first attempt found a byte of an agent's edit file
    changed after its last probe op, and whose retry passed, fails the plan with a
    `verify` result."""
    params = {**PARAMS, "iterations": 1, "probes": ["edit"], "probe_ops": 2}
    with monkeypatch.context() as m:
        before_verify(m, lambda run: rewrite(run / PROBE_EDIT, flip_last))
        failed = run_session(tmp_path / "a", params).record
    retry = run_session(tmp_path / "b", params).record
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep a wrong probe file that a clean retry follows",
            "targets": {"t": str(tmp_path / "a" / "target")},
            "jobs": [
                {
                    "name": "probes",
                    "scenario": "agent.session",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": params,
                }
            ],
        }
    )
    [(_, _, spec)] = expand(plan)
    records = [
        RunRecord.model_validate({**r, "job_id": spec.job_id}) for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)

    assert (failed["error"]["kind"], retry["status"]) == ("verify_mismatch", "ok")
    assert verdict.verdict == "fail"
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("verify", "fail", "verify mismatch")
    ]


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(GIT, id="git", marks=[needs_git, pytest.mark.integration]),
        pytest.param(UNTAR, id="untar", marks=pytest.mark.integration),
        pytest.param({"start_method": "copy"}, id="copy"),
    ],
)
def test_clean_retry_keeps_wrong_startup_input(
    extra: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Damage found in a failed start fails the plan even if the retry passes.
    Each case runs agent.session twice. The git and untar cases took 1.5 s or more
    in each of two local 2-CPU runs, so they run with the integration tests."""
    params = {**PARAMS, **extra}

    def break_input(run: Path) -> None:
        if extra == GIT:
            obj = min((run / "repo.git" / "objects").glob("??/*"))
            obj.chmod(0o644)
            flip_byte_at(obj, obj.stat().st_size // 2)
        elif extra == {"start_method": "copy"}:
            (run / "src/d0000/f00000000").unlink()
        else:
            os.truncate(run / "source.tar", 10240)

    with monkeypatch.context() as m:
        before_phase(m, "startup", break_input)
        failed = run_session(tmp_path / "a", params).record
    retry = run_session(tmp_path / "b", params).record
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep damage to a startup input after a clean retry",
            "targets": {"t": str(tmp_path / "a" / "target")},
            "jobs": [
                {
                    "name": "startup",
                    "scenario": "agent.session",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": params,
                }
            ],
        }
    )
    [(_, _, spec)] = expand(plan)
    records = [
        RunRecord.model_validate({**r, "job_id": spec.job_id}) for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)

    assert (failed["error"]["kind"], retry["status"]) == ("verify_mismatch", "ok")
    assert verdict.verdict == "fail"
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("verify", "fail", "verify mismatch")
    ]


@pytest.mark.parametrize(
    ("plant", "kind", "words"),
    [
        pytest.param(
            lambda run, _: rewrite(run / PROBE_APPEND, flip_last),
            "verify_mismatch",
            f"{{run}}/{PROBE_APPEND} {ON_APPEND.format(op=1)}",
            id="flipped",
        ),
        pytest.param(
            close_eio("read_whole_and_close", PROBE_APPEND),
            "io_error",
            f"op-append faults: close EIO 1, first op-append: close of "
            f"{{run}}/{PROBE_APPEND} raised EIO; 11 of 11 files checked",
            id="close",
        ),
        pytest.param(
            lambda _, monkeypatch: eio_once("read_whole_and_close", PROBE_APPEND)(
                monkeypatch
            ),
            "io_error",
            f"op-append faults: read EIO 1, first op-append: read of "
            f"{{run}}/{PROBE_APPEND} raised EIO; 10 of 11 files checked",
            id="read",
        ),
    ],
)
def test_probe_files_are_verified_before_cleanup(
    plant: Plant,
    kind: str,
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `cleanup`, which removes each private workspace with its probe files,
    each rank judges its agents' probe files after the last probe phase, before
    cleanup starts, so a flipped append record fails the run naming the file
    once the cleanup phase has run too. A close or a read of the file that fails
    there is a fault of that phase, `op-append`, named by it as the reader,
    beside the 10 workspace files that the phase's check of the episode
    judged."""
    run = AgentSession.run_phase

    def plant_after(
        self: AgentSession,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
    ) -> None:
        run(self, phase, ctx, params, rec)
        if phase.name == "op-append":
            plant(ctx.target / "prism-agent" / ctx.run_id, monkeypatch)

    monkeypatch.setattr(AgentSession, "run_phase", plant_after)

    s = run_session(tmp_path, {"probes": ["append"], "probe_ops": 2, "cleanup": True})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": kind,
            "message": words.format(run=s.run),
            "rank": 0,
            "capability": None,
        },
    )
    assert [name for name, _, _ in s.phases()] == [
        "startup",
        "steady",
        "op-append",
        "cleanup",
    ]


@pytest.mark.parametrize("share", ["private", "tree"])
def test_probe_file_finding_outlives_a_later_failure(
    share: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe file judged wrong stays the run's lead when the agents' replay
    that follows it in verify raises EIO: the run fails with `verify_mismatch`
    naming the file, the EIO after it."""
    edited = PROBE_EDIT if share == "private" else PROBE_SHARED_EDIT
    words = ON_EDIT if share == "private" else ON_SHARED

    def eio(self: AgentSession, ctx: RunContext, params: Any, check: Any) -> None:
        raise OSError(errno.EIO, "planted", "x")

    before_verify(monkeypatch, lambda run: rewrite(run / edited, flip_last))
    monkeypatch.setattr(AgentSession, "_verify_agents", eio)

    s = run_session(tmp_path, {"probes": ["edit"], "probe_ops": 2, "share": share})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{s.run}/{edited} {words}; rank 0 also failed, "
            "scenario_error: [Errno 5] planted: 'x'",
            "rank": 0,
            "capability": None,
        },
    )


# A verify finding of a rank other than rank 0 reaches rank 0 at the runner's
# agreement on verify, so a rank lost at that agreement drops it until every
# rank's findings are collected at the end of the run, as test_custody.py pins.
@pytest.mark.parametrize(
    ("holder", "later", "codes", "after"),
    [
        (0, "eio", {0: 4, 1: 4, 2: 4}, "scenario_error: [Errno 5] planted: 'x'"),
        (2, "eio", {0: 4, 1: 4, 2: 4}, "scenario_error: [Errno 5] planted: 'x'"),
        pytest.param(
            0,
            "lost",
            {0: 4, 2: 4},
            "rank_lost: lost rank 1",
            marks=pytest.mark.integration,
        ),
        (2, "lost", {0: 4, 2: 4}, "rank_lost: lost rank 1"),
    ],
    ids=["rank0-eio", "rank2-eio", "rank0-lost", "rank2-lost"],
)
def test_probe_file_finding_survives_another_ranks_failure(
    holder: int,
    later: str,
    codes: dict[int, int],
    after: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of 3 ranks under `share=private`, rank `holder` finds a byte of its agent's
    edit file changed after the last probe op, and once rank 1's own verify ends
    it raises EIO or drops its hub link, so the other ranks meet the loss at the
    runner's agreement on verify. The record keeps the holder's
    `verify_mismatch` naming the file, with rank 1's failure after it. Its
    `rank0-lost` case runs agent.session on thread ranks and took 1.5 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""
    verify = AgentSession.verify
    edited = f"rank{holder}/ws/d0000/.p-edit-a{holder:05d}"

    def plant_or_fail(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        if ctx.rank.rank == holder:
            rewrite(ctx.target / "prism-agent" / ctx.run_id / edited, flip_last)
        verify(self, ctx, params)
        if ctx.rank.rank == 1 and later == "eio":
            raise OSError(errno.EIO, "planted", "x")
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)

    monkeypatch.setattr(AgentSession, "verify", plant_or_fail)

    got, record = run_thread_ranks(
        3, tmp_path, {"iterations": 1, "probes": ["edit"], "probe_ops": 2}
    )

    run = tmp_path / "target" / "prism-agent" / record["run_id"]
    assert (got, record["error"]) == (
        codes,
        {
            "kind": "verify_mismatch",
            "message": f"{run}/{edited} {ON_EDIT}; rank 1 also failed, {after}",
            "rank": holder,
            "capability": None,
        },
    )


def test_rank0_replays_each_agent_with_the_steps_it_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` with share groups of 1 agent at 2 ranks, agent 0 runs 2
    of its 3 steady steps and agent 1 runs all 3, as agents that a stonewall
    stops at different steps do. Rank 0 replays each agent's edits for the steps
    it ran, so each group's tree holds what its agent wrote and the run ends ok,
    with 5 steady steps. Replaying an agent with another's count would miss the
    last step of agent 1 and count a violation of each file it edited."""
    steady = AgentSession._steady

    def fewer_for_agent_0(
        self: AgentSession,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
        env: Any,
        plan: Any,
        n: int,
        episode: int,
    ) -> tuple[list[int], int]:
        return steady(
            self, phase, ctx, params, rec, env, plan, n - (env.g == 0), episode
        )

    monkeypatch.setattr(AgentSession, "_steady", fewer_for_agent_0)

    codes, record = run_thread_ranks(2, tmp_path, {"share": "tree", "share_group": 1})

    steady_phase = next(p for p in record["phases"] if p["name"] == "steady")
    assert (codes, record["error"], steady_phase["ops"], checks_of(record)) == (
        {0: 0, 1: 0},
        None,
        5,
        [["atomic_replace", True, 80, 0], ["no_estale", True, 60, 0]],
    )


def test_rank0_alone_judges_the_shared_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` at 2 ranks, rank 0 alone judges the shared tree, its
    append file, and its edit file in verify, and rank 1 only its agent's notes.
    So `atomic_replace` counts the 10 tree files once beside the 72 steady
    lstats and reads that `no_estale` also counts, `append_atomic` counts the 4
    records once, and an EIO of rank 1's read of its notes fails the run with 0
    of the 1 file that rank 1 judges checked."""
    real = faults_module.read_whole_and_close

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(path)
        if str(path).endswith("/notes/r00001.log"):
            return Fault("read", "EIO", str(path)), shut
        return got, shut

    monkeypatch.setattr(agent, "read_whole_and_close", read)

    codes, record = run_thread_ranks(
        2, tmp_path, {"share": "tree", "probes": ["append", "edit"], "probe_ops": 2}
    )

    run = tmp_path / "target" / "prism-agent" / record["run_id"]
    assert (codes, record["error"], checks_of(record)) == (
        {0: 4, 1: 4},
        {
            "kind": "scenario_error",
            "message": "verify faults: read EIO 1, first verify: read of "
            f"{run}/notes/r00001.log raised EIO; 0 of 1 files checked",
            "rank": 1,
            "capability": None,
        },
        [
            ["atomic_replace", True, 82, 0],
            ["no_estale", True, 72, 0],
            ["append_atomic", True, 4, 0],
        ],
    )


def test_rank0_judges_no_shared_tree_without_every_ranks_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` at 2 ranks, rank 1's exchange of its steady steps
    raises, so rank 0 cannot replay rank 1's edits and judges no file of the
    shared tree: the run fails with rank 1's error alone, and `atomic_replace`
    counts the 72 steady lstats and reads that `no_estale` also counts, and no
    tree file."""
    exchange = AgentSession.exchange

    def failed_on_rank1(
        self: AgentSession, ctx: RunContext, params: AgentSessionParams
    ) -> Any:
        if ctx.rank.rank == 1:
            raise OSError(errno.EIO, "planted in rank 1's exchange")
        return exchange(self, ctx, params)

    monkeypatch.setattr(AgentSession, "exchange", failed_on_rank1)

    codes, record = run_thread_ranks(2, tmp_path, {"share": "tree"})

    assert (codes, record["error"], checks_of(record)) == (
        {0: 4, 1: 4},
        {
            "kind": "scenario_error",
            "message": "[Errno 5] planted in rank 1's exchange",
            "rank": 1,
            "capability": None,
        },
        [["atomic_replace", True, 72, 0], ["no_estale", True, 72, 0]],
    )


def test_probe_file_read_fault_is_no_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO of the read of a probe file leaves that file unjudged: the run fails
    with `scenario_error` naming the fault and the files that verify checked for
    wrong data, the 10 files of the source, the 10 tree files, the notes, and
    the 2 probe files, not with `verify_mismatch`."""
    read = faults_module.read_whole_and_close

    def eio(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith(".p-append-a00000"):
            return Fault("read", "EIO", path), None
        return read(path)

    monkeypatch.setattr(agent, "read_whole_and_close", eio)

    s = run_session(tmp_path, {"probes": ["append", "edit"], "probe_ops": 2})

    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": f"verify faults: read EIO 1, first verify: read of "
            f"{s.run}/{PROBE_APPEND} raised EIO; 22 of 23 files checked",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("probe", "share", "path", "length", "defect"),
    [
        (
            "append",
            "private",
            PROBE_APPEND,
            257,
            "holds 257 bytes that are not the start of what probe ops wrote there",
        ),
        (
            "edit",
            "private",
            PROBE_EDIT,
            9,
            "holds 9 bytes that are not the start of what probe ops wrote there",
        ),
        (
            "edit",
            "tree",
            PROBE_SHARED_EDIT,
            9,
            "holds 9 bytes that are not the start of what probe ops wrote there",
        ),
    ],
)
@pytest.mark.parametrize("changed", [False, True])
def test_probe_file_judges_bytes_before_eio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: str,
    share: str,
    path: str,
    length: int,
    defect: str,
    changed: bool,
) -> None:
    """A cut probe file proves wrong data when its bytes fit no expected record."""
    read = faults_module.read_whole_and_close

    def cut(name: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read(name)
        if not name.endswith(path):
            return got, shut
        assert isinstance(got, bytes) and len(got) > length
        held = got[:length]
        if changed:
            held = held[:-1] + bytes([held[-1] ^ 0xFF])
        return faults_module._cut(Fault("read", "EIO", name), held), shut

    monkeypatch.setattr(agent, "read_whole_and_close", cut)
    s = run_session(tmp_path, {"probes": [probe], "probe_ops": 2, "share": share})
    fault = f"read of {s.run}/{path} raised EIO"
    expected = f"verify faults: read EIO 1, first verify: {fault}; "
    expected += (
        "1 of 2 files, 10 of 10 shared files checked"
        if share == "tree"
        else "21 of 22 files checked"
    )
    if changed:
        expected = f"{s.run}/{path} {defect} before {fault}; {expected}"
    assert (s.code, s.record["error"]["kind"], s.record["error"]["rank"]) == (
        4,
        "verify_mismatch" if changed else "scenario_error",
        0,
    )
    assert s.record["error"]["message"] == expected


def test_probe_records_hold_one_tail() -> None:
    """An agent's records for 1000 ops of 1 MiB hold 1 MiB and 1000 stamps, not one
    tail per op. A child forked from the test thread traces them, so no other
    thread's allocations count."""
    params = AgentSessionParams.model_validate(
        {**PARAMS, "probes": ["append"], "probe_ops": 1000, "note_size": "1MiB"}
    )

    def traced() -> tuple[int, int]:
        tracemalloc.start()
        try:
            records = agent._probe_records(params, 0)
            return len(records), tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()

    count, held = in_fork(traced)
    assert (count, (1 << 20) < held < (1 << 20) + 200_000) == (1000, True), held


@pytest.mark.integration
def test_burst_is_the_slowest_agent_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe op's burst ends when the slowest agent's op ends. It forks worker
    processes and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    become = workers.become_worker

    def burst_ns(slow_g: int, slow_ns: int) -> int:
        clock = TickingClock()

        def costly(cls: OpClass, f: str, d: str, g: int, *rest: Any) -> int:
            clock.advance(slow_ns if g == slow_g else 1000)
            return probe_op(cls, f, d, g, *rest)

        def ahead(fd: int, prctl: Callable[..., int]) -> None:
            become(fd, prctl)
            clock.advance(lead_ns)

        monkeypatch.setattr(agent, "probe_op", costly)
        # Each forked agent ticks its own copy of the fake clock, so the rank's
        # reads after the fork and its wait for the aligned start, the release
        # lead plus the 1 ms its sleep lands late, put its t0 past the copy.
        # Starting the copy 1 ms past that keeps every agent op after t0 and its
        # first sleep before the due time.
        lead_ns = 2_000_000 + runner._RELEASE_LEAD_NS
        monkeypatch.setattr(workers, "become_worker", ahead)
        # A sleep lands 1 ms past its end.
        s = run_session(
            tmp_path / f"{slow_g}-{slow_ns}",
            {"probes": ["stat"], "agents_per_rank": 2},
            clock=clock,
            sleep=lambda ns: clock.advance(ns + 1_000_000),
        )
        assert s.code == 0, s.record["error"]
        [burst] = s.raw("op-stat")["burst_ns"]
        return int(burst)

    # The sleep lands 1 ms past the due time, so the burst is 1 ms, the slow
    # agent's op, and 4 clock ticks, whichever agent is slow. A sum over agents
    # would double it.
    assert [burst_ns(0, 5000), burst_ns(1, 9000)] == [1_005_004, 1_009_004]


@pytest.mark.parametrize(
    ("agents_per_rank", "wakes"),
    # The forked wakes are measured on the fake clock.
    [(1, (0, 0, 0)), (2, (1_999_996, 2_039_991, 1_415_017))],
    ids=["in-process", "forked"],
)
def test_phase_raw_docs_keep_each_agents_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agents_per_rank: int,
    wakes: tuple[int, int, int],
) -> None:
    """The raw docs keep each agent's ops, lags, probe ends, step part sums,
    pauses, startup bytes, and CPU keys alike for the agent in the rank's process
    and for forked agents. Only forked agents count wake lags, and each agent's
    deadline miss counts apart from them."""
    clock = TickingClock()
    if agents_per_rank > 1:
        become = workers.become_worker

        def ahead(fd: int, prctl: Callable[..., int]) -> None:
            become(fd, prctl)
            # fork(2) gives each agent its own copy of the clock, which must
            # start past the rank's t0.
            clock.advance(2_000_000 + runner._RELEASE_LEAD_NS)

        monkeypatch.setattr(workers, "become_worker", ahead)

    s = run_session(
        tmp_path,
        {
            "agents_per_rank": agents_per_rank,
            "release": "deadline",
            "duration_s": None,
            "think_ms": 0.125,
            "think_dist": "fixed",
            "probes": ["stat"],
            "probe_ops": 2,
            "probe_gap_ms": 0.5,
        },
        clock=clock,
        sleep=clock.advance,
    )

    assert s.code == 0, s.record["error"]
    startup, steady, probe = s.raw("startup"), s.raw("steady"), s.raw("op-stat")
    assert startup["agent_ops"] == [1] * agents_per_rank
    assert steady["agent_ops"] == [3] * agents_per_rank
    assert probe["agent_ops"] == [2] * agents_per_rank
    assert startup["lag_ns"] == {"n": 0, "p50": 0, "p99": 0, "max": 0}
    assert steady["lag_ns"] == {"n": 3 * agents_per_rank, "p50": 1, "p99": 1, "max": 1}
    assert probe["go_miss_ns"] == {
        "n": 2 * agents_per_rank,
        "p50": 1,
        "p99": 1,
        "max": 1,
    }
    assert probe["burst_ns"] == [4, 4]
    for raw, wake in zip((startup, steady, probe), wakes, strict=True):
        assert raw["release_ns"] == {
            "n": 0 if agents_per_rank == 1 else 2,
            "p50": wake,
            "p99": wake,
            "max": wake,
        }
    for raw in (startup, steady):
        assert raw["release_go_miss_ns"] == {
            "n": agents_per_rank,
            "p50": 1,
            "p99": 1,
            "max": 1,
        }
    assert steady["agent_think_ns"] == [375_000] * agents_per_rank
    steps = 3 * agents_per_rank
    assert steady["step_part_ns"] == {
        "lstat_pass": {"n": steps, "ops": 10 * steps, "ns": steps},
        "search": {"n": steps, "ops": 2 * steps, "ns": steps},
        "edit": {"n": steps, "ops": 2 * steps, "ns": steps},
        "note": {"n": steps, "ops": steps, "ns": steps},
    }
    assert startup["startup_moved_bytes"] == [30_000] * agents_per_rank
    assert startup["startup_offloaded_bytes"] == [0] * agents_per_rank
    assert [sorted(entry) for entry in steady["agent_cpu"]] == [
        [
            "child_system_us",
            "child_user_us",
            "involuntary_switches",
            "system_us",
            "user_us",
            "voluntary_switches",
        ]
    ] * agents_per_rank


@pytest.mark.parametrize(
    ("extra", "picks"),
    [
        pytest.param({}, [(5, 1), (5, 2), (5, 3)], id="private"),
        pytest.param({"share": "tree"}, [(1, 1), (1, 2), (1, 3)], id="tree"),
        pytest.param({"share": "file"}, [(1, 0), (1, 0), (1, 0)], id="file"),
        # Measured, Python 3.12.15.
        pytest.param(
            {"share": "tree", "zipf_s": 1.1}, [(1, 2), (1, 1), (1, 0)], id="zipf"
        ),
    ],
)
def test_probe_picks(extra: dict[str, Any], picks: list[tuple[int, int]]) -> None:
    params = AgentSessionParams.model_validate(
        {**PARAMS, "num_files": 16, "probe_ops": 3, "seed": 0, **extra}
    )
    assert probe_picks(params, 1, 8, 4) == picks


def test_release_deadline() -> None:
    """The shared start time is 2 ms plus 20 us per agent after the phase start."""
    starts = [(0, 1), (0, 128), (1_000, 1024)]
    assert [workers.release_deadline(t0, n) for t0, n in starts] == [
        2_020_000,
        4_560_000,
        22_481_000,
    ]


REPORT_KEYS = [
    "child",
    "counts",
    "cpu",
    "ends_ns",
    "lags_ns",
    "parts",
    "startup",
    "steps",
    "think_ns",
]
"""The keys of an agent's report beside its spans under `release=sequential`."""
COORDINATOR_KEYS = ["gather_tail_ns", "release_send_ns"]


def spy_frames(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """Return the phase frames the rank reads from its agents, by phase name."""
    frames: dict[str, list[dict[str, Any]]] = {}
    finish = workers.Workers.finish

    def kept(
        self: workers.Workers,
        ctx: RunContext,
        phase: PhaseSpec,
        rec: Recorder,
        on_dead: Callable[[int], None] | None = None,
        accepted: list[dict[str, Any] | None] | None = None,
    ) -> list[dict[str, Any]]:
        frames[phase.name] = finish(self, ctx, phase, rec, on_dead, accepted)
        return frames[phase.name]

    monkeypatch.setattr(workers.Workers, "finish", kept)
    return frames


def test_deadline_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under `release=deadline` both agents start startup and steady at the shared
    start time, 2,040,000 ns after `t0`, never before it, and each agent's start
    lag is its start after the wait, not its wake, so the rank's lag is the margin
    plus the latest go miss. The reports gain `wake_ns` and `go_miss_ns`, and
    `release_ns` keeps the wakes. A probe phase keeps its own due times."""
    frames = spy_frames(monkeypatch)
    extra = {"agents_per_rank": 2, "release": "deadline", "probes": ["stat"]}

    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    for phase in s.record["phases"][:2]:
        raw = s.raw(phase["name"])
        assert raw["release_margin_ns"] == 2_040_000
        assert raw["release_go_miss_ns"]["n"] == raw["release_ns"]["n"] == 2
        lag = phase["per_rank"][0]["start_lag_ns"]
        assert lag == 2_040_000 + raw["release_go_miss_ns"]["max"]
        assert raw["release_ns"]["max"] < lag
        docs = [f["phase"] for f in frames[phase["name"]]]
        assert all(d["first_op_offset_ns"] >= d["start_lag_ns"] for d in docs)
        assert [sorted(f["extra"]) for f in frames[phase["name"]]] == [
            sorted([*REPORT_KEYS, "go_miss_ns", "wake_ns"])
        ] * 2
        coordinator = raw["coordinator"]
        assert sorted(coordinator) == COORDINATOR_KEYS
        assert 0 < coordinator["release_send_ns"] <= phase["wall_ns"]
        # Every agent op ends after the start time.
        assert 0 < coordinator["gather_tail_ns"] <= phase["wall_ns"] - 2_040_000
    probe = s.raw("op-stat")
    assert ("go_miss_ns" in probe, "release_margin_ns" in probe) == (True, False)
    assert [sorted(f["extra"]) for f in frames["op-stat"]] == [REPORT_KEYS] * 2


def test_sequential_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under the default `release=sequential` each agent starts when its start
    message arrives: its report holds no release keys, the raw files no margin and
    no go misses, and the rank's start lag is its latest agent's wake."""
    frames = spy_frames(monkeypatch)

    s = run_session(tmp_path, {"agents_per_rank": 2})

    assert s.code == 0, s.record["error"]
    for phase in s.record["phases"]:
        raw = s.raw(phase["name"])
        assert ("release_margin_ns" in raw, "release_go_miss_ns" in raw) == (
            False,
            False,
        )
        assert sorted(raw["coordinator"]) == COORDINATOR_KEYS
        assert phase["per_rank"][0]["start_lag_ns"] == raw["release_ns"]["max"]
        assert [sorted(f["extra"]) for f in frames[phase["name"]]] == [REPORT_KEYS] * 2


def test_gather_tail_without_ops(tmp_path: Path) -> None:
    """When neither agent runs a steady step before the 1 ms stonewall, the rank's
    gather tail is 0, since no agent op ended."""
    extra = {
        "agents_per_rank": 2,
        "think_ms": 1000.0,
        "think_dist": "fixed",
        "duration_s": 0.001,
    }

    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    steady = s.raw("steady")["coordinator"]["gather_tail_ns"]
    assert (s.record["phases"][1]["ops"], steady) == (0, 0)


def test_deadline_release_in_the_rank(tmp_path: Path) -> None:
    """With one agent the rank itself waits for the start time, 2,020,000 ns after
    `t0`, inside the phase window, and keeps no coordinator costs. Each clock
    reading moves the clock 1 ns, so the wait ends 1 ns late."""
    clock = TickingClock()

    s = run_session(tmp_path, {"release": "deadline"}, clock=clock, sleep=clock.advance)

    assert s.code == 0, s.record["error"]
    for phase in s.record["phases"]:
        raw = s.raw(phase["name"])
        assert raw["release_margin_ns"] == 2_020_000
        assert raw["release_go_miss_ns"] == {"n": 1, "p50": 1, "p99": 1, "max": 1}
        assert "coordinator" not in raw
        assert phase["wall_ns"] >= 2_020_000


def test_startup_window_holds_only_the_base_readings(tmp_path: Path) -> None:
    """On a clock that each reading moves 1 ns, the startup window holds only the
    3 readings of the base, and the startup raw file's `lag_ns` counts nothing."""
    clock = TickingClock()

    s = run_session(tmp_path, {}, clock=clock, sleep=clock.advance)

    assert s.code == 0, s.record["error"]
    raw = s.raw("startup")
    assert (s.record["phases"][0]["wall_ns"], raw["lag_ns"]["n"]) == (3, 0)


def test_startup_compare_sits_between_the_span_and_t1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compare after the startup op's span advances the clock by 10**9 ns.
    The phase time includes that second. The op's latency stays at 1 ns."""
    clock = TickingClock()
    judge = AgentSession._judge_start_reads

    def slow_judge(
        self: AgentSession,
        ctx: RunContext,
        stage: str,
        env: agent._StepEnv,
        read_backs: list[int],
    ) -> None:
        judge(self, ctx, stage, env, read_backs)
        clock.advance(10**9)

    monkeypatch.setattr(AgentSession, "_judge_start_reads", slow_judge)

    s = run_session(tmp_path, {}, clock=clock, sleep=clock.advance)

    assert s.code == 0, s.record["error"]
    startup = s.record["phases"][0]
    assert (startup["wall_ns"], startup["latency"]["max_ns"]) == (1_000_000_003, 1)


@pytest.mark.parametrize(
    ("wake", "cpus", "slack", "spins", "naps", "miss"),
    [
        pytest.param(0, 2, 0, [2_039_999], [], 1, id="spin"),
        pytest.param(0, 2, 250_000, [2_039_999], [], 250_001, id="spin-late-sleep"),
        pytest.param(0, 1, 0, [], [2_039_999], 1, id="sleep"),
        pytest.param(0, 1, 50_000, [], [2_039_999], 50_001, id="sleep-slack"),
        pytest.param(30_000_000, 2, 0, [], [], 27_960_002, id="late-wake-spin"),
        pytest.param(30_000_000, 1, 0, [], [], 27_960_002, id="late-wake-sleep"),
    ],
)
def test_await_release(
    wake: int,
    cpus: int,
    slack: int,
    spins: list[int],
    naps: list[int],
    miss: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `release=deadline`, of two agents on two allowed CPUs each sleeps with
    `ctx.sleep`, which spins its own last 200 us, until the shared start time,
    2,040,000 ns after `t0`. On one allowed CPU each sleeps with `time.sleep`
    until that time. Each sleep ends `slack` late, and an agent that wakes after the start
    time does not wait. Whatever the wake and the slack, the start lag is the
    clock reading the wait ended on, never before the start time or the wake."""
    clock = TickingClock()
    clock.advance(wake)
    slept: list[int] = []
    napped: list[int] = []

    def sleep(ns: int) -> None:
        slept.append(ns)
        clock.advance(ns + slack)

    def nap(s: float) -> None:
        napped.append(round(s * 10**9))
        clock.advance(round(s * 10**9) + slack)

    monkeypatch.setattr(time, "sleep", nap)
    ctx = RunContext(RankContext.resolve({}), LocalComm(), clock, sleep, tmp_path, "r1")
    params = AgentSessionParams(agents_per_rank=2, release="deadline")
    [steady] = [p for p in AgentSession().phases(params) if p.name == "steady"]

    released = agent._await_release(ctx, params, steady, 0, cpus)

    assert (slept, napped) == (spins, naps)
    assert released == {
        "wake_ns": wake,
        "go_miss_ns": miss,
        "start_lag_ns": 2_040_000 + miss,
    }
    assert clock.now_ns() - 1 == released["start_lag_ns"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "extra",
    [{"probes": ["stat"]}, {"release": "deadline"}],
    ids=["probes", "deadline"],
)
def test_checker_ends_on_timed_starts(extra: dict[str, Any]) -> None:
    """tools/check_scenario.py, whose clock moves only when a rank sleeps, ends a
    run with probes or with `release=deadline`, and only the checks that the
    contract row exempts, `bytes` and `stonewall`, fail, because no wait for a due
    time spins on that clock. Each case runs the scenario checker over an
    agent.session case and took 1.5 s or more in each of two local 2-CPU runs, so it
    runs with the integration tests."""
    params = {"num_files": 24, "total_bytes": "24KiB", "iterations": 2}
    verdict = run_case("agent.session", {**params, "duration_s": None, **extra})

    assert [c.id for c in verdict.checks if c.ok is False] == ["bytes", "stonewall"]


MISSED = "needs one {}_target directory on every rank; rank 1 does not see {}/.shared"


@pytest.mark.parametrize(
    ("extra", "made", "message"),
    [
        pytest.param(
            {"share": "tree"},
            None,
            "share=tree " + MISSED.format("workspace", "{ws}"),
            id="tree",
        ),
        pytest.param(
            GIT,
            None,
            "start_method=git_worktree " + MISSED.format("workspace", "{ws}"),
            id="git",
            marks=needs_git,
        ),
        pytest.param(
            {"peer_reads": 1},
            None,
            "peer_reads > 0 " + MISSED.format("memory", "{mem}"),
            id="peer-reads",
        ),
        pytest.param(
            {"memory_scan": True},
            None,
            "memory_scan=true " + MISSED.format("memory", "{mem}"),
            id="memory-scan",
        ),
        pytest.param(
            {"share": "file", "probe_root": "memory", "probes": ["append"]},
            "ws",
            "probe_root=memory with share=file " + MISSED.format("memory", "{mem}"),
            id="probe-memory",
        ),
        pytest.param(
            {"share": "file", "probe_root": "memory", "probes": ["append"]},
            None,
            "share=file " + MISSED.format("workspace", "{ws}"),
            id="workspace-before-memory",
        ),
    ],
)
def test_shared_roles(
    extra: dict[str, Any], made: str | None, message: str, tmp_path: Path
) -> None:
    """Rank 1 raises kind `context_conflict` when it does not see the `.shared` marker
    of a role root that ranks share, here because no rank 0 made the markers, and
    names the first such role and why it is shared."""
    roots = {name: tmp_path / name / "prism-agent" / "r1" for name in ("ws", "mem")}
    for root in roots.values():
        root.mkdir(parents=True)
    if made is not None:
        (roots[made] / ".shared").touch()
    targets = {"workspace_target": f"{tmp_path}/ws", "memory_target": f"{tmp_path}/mem"}
    params = AgentSessionParams.model_validate({**PARAMS, **extra, **targets})

    with pytest.raises(UsageError) as err:
        set_up(tmp_path, params, rank=1, world=2)

    assert (err.value.kind, str(err.value)) == (
        ErrorKind.CONTEXT_CONFLICT,
        message.format(**roots),
    )


def test_shared_marker_behind_a_negative_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_step_order: StepOrder
) -> None:
    """Rank 1 finds the `.shared` marker that the setup rank made on another node,
    though its NFS client holds a negative lookup of `prism-agent`, as a node keeps
    after an earlier job's teardown removed it, and goes on with setup."""
    params = AgentSessionParams.model_validate({**PARAMS, "share": "tree"})
    client = threading.local()
    names = ("stat", "open", "scandir")
    real_calls = [getattr(os, name) for name in names]
    hidden = stale_lookups(monkeypatch, tmp_path / "prism-agent")

    def only_rank1(
        real: Callable[..., object], stale: Callable[..., object]
    ) -> Callable[..., object]:
        def lookup(*args: object, **kwargs: object) -> object:
            call = stale if getattr(client, "rank1", False) else real
            return call(*args, **kwargs)

        return lookup

    for name, real in zip(names, real_calls, strict=True):
        monkeypatch.setattr(os, name, only_rank1(real, getattr(os, name)))

    def rank1() -> SetupResult:
        client.rank1 = True
        return set_up(tmp_path, params, rank=1, world=2)

    in_step_order([functools.partial(set_up, tmp_path, params, world=2), rank1])

    assert hidden == set()


WAVE = [("startup", 1, 10000), ("steady", 3, 12768), ("cleanup", 1, 0)]
TWO_WAVES = [(f"{name}-{e}", ops, n) for e in range(2) for name, ops, n in WAVE]


def test_only_startup_has_an_aligned_start_across_episodes() -> None:
    """Only startup starts on every rank at once when episodes repeat."""
    params = AgentSessionParams.model_validate({"episodes": 2, "cleanup": True})
    phases = AgentSession().phases(params)
    page = Path(agent.__file__).with_name("docs") / "agent.session.md"
    line = next(
        line
        for line in page.read_text().splitlines()
        if line.startswith("- `episodes` (default 1)")
    )
    assert (
        [phase.name for phase in phases if phase.aligned_start],
        "Each startup phase starts on every rank at once" in line,
        "Each phase starts on every rank at once" in line,
    ) == (["startup-0", "startup-1"], True, False)


@pytest.mark.parametrize(
    ("extra", "phases", "notes"),
    [
        pytest.param({"cleanup": True}, WAVE, 768, id="one"),
        pytest.param({"cleanup": True, "episodes": 2}, TWO_WAVES, 1536, id="two"),
        pytest.param(
            {"cleanup": True, "episodes": 2, **GIT},
            TWO_WAVES,
            1536,
            id="two-git",
            marks=needs_git,
        ),
        pytest.param(
            COMMITTED_EPISODES, TWO_WAVES, 1536, id="two-git-commit", marks=needs_git
        ),
        pytest.param(
            {"cleanup": True, "episodes": 2, **GIT, "agents_per_rank": 2},
            [(name, 2 * ops, 2 * n) for name, ops, n in TWO_WAVES],
            1536,
            id="two-git-2-agents",
            marks=[needs_git, pytest.mark.integration],
        ),
    ],
)
def test_episodes(
    extra: dict[str, Any],
    phases: list[tuple[str, int, int]],
    notes: int,
    tmp_path: Path,
) -> None:
    """Its `two-git-2-agents` case starts git children and took 1.5 s or more in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    assert s.phases() == phases
    assert not (s.run / "rank0" / "ws").exists()
    data = (s.run / "notes" / "r00000.log").read_bytes()
    assert len(data) == notes
    # A note starts with the agent and the step as two little-endian u64s, and the
    # steps continue across episodes.
    steps = [
        int.from_bytes(data[i + 8 : i + 16], "little") for i in range(0, notes, 256)
    ]
    assert steps == list(range(notes // 256))
    agents = extra.get("agents_per_rank", 1)
    for name, _, _ in phases:
        if name.startswith("steady"):
            assert s.raw(name)["agent_think_ns"] == [0] * agents
    # Only the first startup keeps what setup cost.
    assert [n for n, _, _ in phases if "harness" in s.raw(n)] == [phases[0][0]]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_cleanup_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = AgentSession.run_phase

    def deny_then_run(
        self: AgentSession, phase: PhaseSpec, ctx: RunContext, *args: Any
    ) -> None:
        if phase.name != "cleanup":
            return real(self, phase, ctx, *args)
        held = ctx.target / "prism-agent" / ctx.run_id / "rank0" / "ws" / "d0000"
        held.chmod(0o500)
        try:
            return real(self, phase, ctx, *args)
        finally:
            held.chmod(0o755)

    monkeypatch.setattr(AgentSession, "run_phase", deny_then_run)

    s = run_session(tmp_path, {"cleanup": True})

    assert (s.code, s.record["error"]["kind"]) == (4, "io_error")
    assert re.match(
        r"cleanup of .*/rank0/ws gave \[Errno 13\] Permission denied",
        s.record["error"]["message"],
    )


def plant_busy_unlink(
    monkeypatch: pytest.MonkeyPatch, agent1: Collection[str] = ()
) -> None:
    """Make the unlink of each `f00000003` by `shutil.rmtree`, which passes a
    `dir_fd`, fail with EBUSY, and in agent 1's workspace of a 1-rank run that of
    each name of `agent1` too."""
    real = os.unlink

    @functools.wraps(real)
    def busy(path: Any, *, dir_fd: int | None = None) -> None:
        if dir_fd is not None and (
            path == "f00000003"
            or path in agent1
            and os.readlink(f"/proc/self/fd/{dir_fd}").endswith("/rank1/ws/d0000")
        ):
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), path)
        real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", busy)


@pytest.mark.parametrize("agents", [1, 2])
def test_cleanup_count(
    agents: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `cleanup_errors=count` an unlink that fails in each agent's cleanup is
    counted with the two directories it leaves, the run ends ok, and teardown, whose
    unlinks pass no `dir_fd`, removes what was left."""
    plant_busy_unlink(monkeypatch)
    extra = {"cleanup": True, "cleanup_errors": "count", "agents_per_rank": agents}

    s = run_session(tmp_path, {**extra, "keep": False})

    assert s.code == 0, s.record["error"]
    ws = f"{s.run}/rank0/ws"
    raw = s.raw("cleanup")
    assert raw["cleanup_faults"] == {
        "estale": 0,
        "faults": {"rmdir ENOTEMPTY": 2 * agents, "unlink EBUSY": agents},
        "fault_first": {
            "unlink EBUSY": f"agent 0 cleanup: unlink of {ws}/d0000/f00000003 "
            "raised EBUSY",
            "rmdir ENOTEMPTY": f"agent 0 cleanup: rmdir of {ws}/d0000 raised ENOTEMPTY",
        },
    }
    assert list(raw["cleanup_faults"]["fault_first"]) == [
        "unlink EBUSY",
        "rmdir ENOTEMPTY",
    ]
    assert raw["cleanup_left"] == {
        "files": agents,
        "dirs": 2 * agents,
        "first": f"{ws}/d0000/f00000003",
    }
    assert list((tmp_path / "target").iterdir()) == []


def test_cleanup_count_episodes(tmp_path: Path) -> None:
    """A counted cleanup that leaves nothing lets the next episode run."""
    s = run_session(
        tmp_path, {"cleanup": True, "cleanup_errors": "count", "episodes": 2}
    )

    assert s.code == 0, s.record["error"]
    assert s.phases() == TWO_WAVES


def test_cleanup_count_left_before_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counted cleanup that leaves an entry fails the run before the next
    startup, naming the entry, and keeps its raw file."""
    plant_busy_unlink(monkeypatch)

    s = run_session(
        tmp_path, {"cleanup": True, "cleanup_errors": "count", "episodes": 2}
    )

    ws = f"{s.run}/rank0/ws"
    assert (s.code, s.record["error"]["kind"]) == (4, "io_error")
    assert s.record["error"]["message"] == (
        f"cleanup-0 left {ws}/d0000/f00000003, and startup-1 needs every workspace gone"
    )
    assert s.phases() == TWO_WAVES[:2]
    assert s.raw("cleanup-0")["cleanup_left"]["files"] == 1


def plant_spent_rmdir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the rmdir of each `d0000` by `shutil.rmtree`, which passes a `dir_fd`,
    fail with EMFILE, which `rmtree_counting` raises instead of counting."""
    real = os.rmdir

    @functools.wraps(real)
    def spent(path: Any, *, dir_fd: int | None = None) -> None:
        if dir_fd is not None and path == "d0000":
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)
        real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", spent)


@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
@pytest.mark.parametrize("raises", [False, True], ids=["returns", "raises"])
def test_raw_counts_stay_out_of_the_phase_window(
    agents: int, raises: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forked agents that return send counts in their phase frames once. The rank's
    own agent reads its counts after t1. The leftover scan follows the closing
    node reading even if cleanup raised after counting an unlink error."""
    plant_busy_unlink(monkeypatch)
    if raises:
        plant_spent_rmdir(monkeypatch)
    finish, counts = Recorder.finish, AgentSession._counts
    phase_frame, end_frame = workers.Workers._next_frame, workers._ReportWait.next_frame
    order: list[str] = []
    frame_counts: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []

    def finished(self: Recorder, t1_ns: int) -> RankPhase:
        result = finish(self, t1_ns)
        if result.name == "cleanup":
            order.append("t1")
        return result

    def counted(
        self: AgentSession, params: AgentSessionParams, kind: str, k: int
    ) -> dict[str, Any]:
        if kind == "cleanup":
            order.append("counts")
        return counts(self, params, kind, k)

    def node(nfs_mounts: Sequence[str], now_ns: int) -> clientstats.NodeReading:
        if "t1" in order:
            order.append("closing node read")
        return clientstats.read_node(nfs_mounts, now_ns)

    def scanned(workspaces: Sequence[str]) -> dict[str, Any]:
        order.append("cleanup_left scan")
        return workflow.cleanup_left(workspaces)

    def take_phase(
        self: workers.Workers, ctx: RunContext, k: int
    ) -> tuple[dict[str, Any], Any]:
        frame, payload = phase_frame(self, ctx, k)
        if frame["phase"] is not None and frame["phase"]["name"] == "cleanup":
            frame_counts.append(frame["extra"]["counts"])
        return frame, payload

    def take_end(
        self: workers._ReportWait,
        ctx: RunContext,
        read: "Callable[[float], tuple[dict[str, Any], array[int]] | None]",
    ) -> dict[str, Any] | None:
        frame = end_frame(self, ctx, read)
        if "t1" in order and frame is not None:
            reports.append(frame["report"])
        return frame

    monkeypatch.setattr(Recorder, "finish", finished)
    monkeypatch.setattr(AgentSession, "_counts", counted)
    monkeypatch.setattr(runner, "read_node", node)
    monkeypatch.setattr(agent, "cleanup_left", scanned)
    monkeypatch.setattr(workers.Workers, "_next_frame", take_phase)
    monkeypatch.setattr(workers._ReportWait, "next_frame", take_end)

    s = run_session(
        tmp_path,
        {"cleanup": True, "cleanup_errors": "count", "agents_per_rank": agents},
    )

    assert (s.code, s.raw("cleanup")["cleanup_faults"]["faults"]) == {
        (1, False): (0, {"rmdir ENOTEMPTY": 2, "unlink EBUSY": 1}),
        (2, False): (0, {"rmdir ENOTEMPTY": 4, "unlink EBUSY": 2}),
        (1, True): (4, {"unlink EBUSY": 1}),
        (2, True): (4, {"unlink EBUSY": 2}),
    }[agents, raises]
    if agents == 1:
        assert [e for e in order if e in ("t1", "counts")] == ["t1", "counts"]
    elif not raises:
        assert frame_counts == [
            {
                "cleanup_faults": {
                    "counts": {"unlink EBUSY": 1, "rmdir ENOTEMPTY": 2},
                    "firsts": {
                        "unlink EBUSY": f"agent {k} cleanup: unlink of "
                        f"{s.run}/rank{k}/ws/d0000/f00000003 raised EBUSY",
                        "rmdir ENOTEMPTY": f"agent {k} cleanup: rmdir of "
                        f"{s.run}/rank{k}/ws/d0000 raised ENOTEMPTY",
                    },
                }
            }
            for k in (0, 1)
        ]
        assert reports == [{"gaps": None}, {"gaps": None}]
    assert [e for e in order if e.endswith(("read", "scan"))] == [
        "closing node read",
        "cleanup_left scan",
    ]


@pytest.mark.parametrize("agents", [1, 2])
def test_cleanup_count_keeps_its_raw_file_through_a_later_raise(
    agents: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counted cleanup that raises after it counted storage errors keeps a raw
    file of only `cleanup_faults` and `cleanup_left`, which hold those errors, in
    the rank's process and with forked agents, each of which reports after the
    phase whatever its cleanup raised. Agent 0 counts one EBUSY and agent 1 two."""
    plant_busy_unlink(monkeypatch, agent1=["f00000005"])
    plant_spent_rmdir(monkeypatch)

    s = run_session(
        tmp_path,
        {"cleanup": True, "cleanup_errors": "count", "agents_per_rank": agents},
    )

    ws = [f"{s.run}/rank{g}/ws" for g in range(agents)]
    spent = (
        "raised EMFILE: the client ran out of file descriptors, a client limit and "
        "not a storage error; raise RLIMIT_NOFILE or fs.file-max"
    )
    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    words = [f"rmdir of {w}/d0000 {spent}" for w in ws]
    assert s.record["error"]["message"] == (
        words[0]
        if agents == 1
        else f"agent 0: {words[0]}; also failed, scenario_error: agent 1: {words[1]}"
    )
    assert s.phases() == {1: ONE_AGENT, 2: TWO_AGENTS}[agents]
    busy = {1: 1, 2: 3}[agents]
    assert s.raw("cleanup") == {
        "cleanup_faults": {
            "estale": 0,
            "faults": {"unlink EBUSY": busy},
            "fault_first": {
                "unlink EBUSY": f"agent 0 cleanup: unlink of {ws[0]}/d0000/f00000003 "
                "raised EBUSY"
            },
        },
        "cleanup_left": {
            "files": busy,
            "dirs": 2 * agents,
            "first": f"{ws[0]}/d0000/f00000003",
        },
    }


def test_cleanup_count_keeps_each_episodes_own_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each counted cleanup's raw file holds only the storage errors of its own
    episode, here an unlink of a tree file that removed it and then raised EIO in
    the first cleanup alone."""
    met = eio_after_first_unlink(monkeypatch)

    s = run_session(
        tmp_path, {"cleanup": True, "cleanup_errors": "count", "episodes": 2}
    )

    assert s.code == 0, s.record["error"]
    ws = f"{s.run}/rank0/ws"
    assert s.raw("cleanup-0")["cleanup_faults"] == {
        "estale": 0,
        "faults": {"unlink EIO": 1},
        "fault_first": {
            "unlink EIO": f"agent 0 cleanup: unlink of {ws}/d0000/{met[0]} raised EIO"
        },
    }
    assert s.raw("cleanup-1")["cleanup_faults"] == {"estale": 0, "faults": {}}


def test_cleanup_count_keeps_no_raw_file_of_part_of_its_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counted cleanup in which a forked agent dies before it sends its report
    keeps no raw file, so no file holds the errors of only some agents."""
    plant_busy_unlink(monkeypatch)
    real = os.rmdir

    @functools.wraps(real)
    def kill_agent1(path: Any, *, dir_fd: int | None = None) -> None:
        held = None if dir_fd is None else os.readlink(f"/proc/self/fd/{dir_fd}")
        if path == "d0000" and held is not None and held.endswith("/rank1/ws"):
            os.kill(os.getpid(), signal.SIGKILL)
        real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", kill_agent1)

    s = run_session(
        tmp_path, {"cleanup": True, "cleanup_errors": "count", "agents_per_rank": 2}
    )

    assert (s.code, s.record["error"]["kind"]) == (4, "rank_lost")
    assert re.fullmatch(
        r"agent 1 \(pid \d+\) died with signal 9 in phase cleanup",
        s.record["error"]["message"],
    )
    assert sorted(p.name for p in s.raw_dir.iterdir()) == [
        "r0-startup.json",
        "r0-steady.json",
    ]


def die_after_frame(monkeypatch: pytest.MonkeyPatch, phase: str, k: int) -> None:
    """Make forked agent k end with SIGKILL once it sent its frame of `phase` and
    read the rank's END, before it sends its report."""
    run, drain = AgentSession._run_agent, runner.drain_deferred
    at = [("", -1)]

    def tracked(
        self: AgentSession,
        spec: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
        j: int,
    ) -> Any:
        at[0] = (spec.name, j)
        return run(self, spec, ctx, params, rec, j)

    def die(ctx: RunContext) -> None:
        if at[0] == (phase, k):
            os.kill(os.getpid(), signal.SIGKILL)
        drain(ctx)

    monkeypatch.setattr(AgentSession, "_run_agent", tracked)
    monkeypatch.setattr(workers, "drain_deferred", die)


@pytest.mark.parametrize("raises", [False, True], ids=["returns", "mixed"])
def test_cleanup_count_combines_frame_and_report(
    raises: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agent 0 counts EBUSY then raises and reports after END. Agent 1 counts three
    faults, sends its phase frame and dies before reporting. The rank received
    both tallies, so it writes a counts-only file. With no raise or death the
    file also has the agents' ops, release and lag spreads, and CPU readings."""
    plant_busy_unlink(monkeypatch)
    if raises:
        die_after_frame(monkeypatch, "cleanup", 1)
        real = os.rmdir

        @functools.wraps(real)
        def spent(path: Any, *, dir_fd: int | None = None) -> None:
            if (
                path == "d0000"
                and dir_fd is not None
                and os.readlink(f"/proc/self/fd/{dir_fd}").endswith("/rank0/ws")
            ):
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)
            real(path, dir_fd=dir_fd)

        monkeypatch.setattr(os, "rmdir", spent)

    s = run_session(
        tmp_path, {"cleanup": True, "cleanup_errors": "count", "agents_per_rank": 2}
    )

    if raises:
        assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
        assert re.fullmatch(
            rf"agent 0: rmdir of .*?/rank0/ws/d0000 {EMFILE_WORDS}; also failed, "
            r"rank_lost: agent 1 \(pid \d+\) died with signal 9 in phase cleanup",
            s.record["error"]["message"],
        )
    else:
        assert (s.code, s.record["error"]) == (0, None)
    assert sorted(p.name for p in s.raw_dir.iterdir()) == [
        "r0-cleanup.json",
        "r0-startup.json",
        "r0-steady.json",
        *([] if raises else ["r0-verify.json"]),
    ]
    raw = s.raw("cleanup")
    if not raises:
        assert raw["agent_ops"] == [1, 1]
        assert sorted(raw) == [
            "agent_ops",
            "cleanup_faults",
            "cleanup_left",
            "coordinator",
            "cpu",
            "lag_ns",
            "release_ns",
        ]
        raw = {k: raw[k] for k in ("cleanup_faults", "cleanup_left")}
    ws = s.run / "rank0" / "ws"
    rmdir_ws = s.run / ("rank1" if raises else "rank0") / "ws"
    assert raw == {
        "cleanup_faults": {
            "estale": 0,
            "faults": {"rmdir ENOTEMPTY": 2 if raises else 4, "unlink EBUSY": 2},
            "fault_first": {
                "unlink EBUSY": f"agent 0 cleanup: unlink of {ws}/d0000/f00000003 raised EBUSY",
                "rmdir ENOTEMPTY": f"agent {int(raises)} cleanup: rmdir of "
                f"{rmdir_ws}/d0000 raised ENOTEMPTY",
            },
        },
        "cleanup_left": {"files": 2, "dirs": 4, "first": f"{ws}/d0000/f00000003"},
    }


@pytest.mark.parametrize("how", ["ok", "send", "read"])
def test_cleanup_count_requires_current_reports_when_agents_raise(
    how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both agents raise after counting and can send counts only in END reports.
    A failed END must not produce a cleanup file from stale or partial reports."""
    plant_busy_unlink(monkeypatch, agent1=["f00000005"])
    plant_spent_rmdir(monkeypatch)
    plant_end(monkeypatch, "cleanup", how)

    s = run_session(
        tmp_path,
        {
            "cleanup": True,
            "cleanup_errors": "count",
            "agents_per_rank": 2,
            "walk": "readdir",
        },
    )

    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    ws0, ws1 = s.run / "rank0" / "ws", s.run / "rank1" / "ws"
    words = f"agent 0: rmdir of {ws0}/d0000 {EMFILE_WORDS}"
    words += (
        f"; also failed, scenario_error: agent 1: rmdir of {ws1}/d0000 {EMFILE_WORDS}"
    )
    if how == "ok":
        assert s.record["error"]["message"] == words
        assert s.raw("cleanup") == {
            "cleanup_faults": {
                "estale": 0,
                "faults": {"unlink EBUSY": 3},
                "fault_first": {
                    "unlink EBUSY": f"agent 0 cleanup: unlink of {ws0}/d0000/f00000003 raised EBUSY",
                },
            },
            "cleanup_left": {"files": 3, "dirs": 4, "first": f"{ws0}/d0000/f00000003"},
        }
    else:
        planted = {
            "send": "[Errno 105] planted first END send failure",
            "read": "[Errno 5] planted second END report read failure",
        }[how]
        assert (
            s.record["error"]["message"]
            == f"{words}; also failed, scenario_error: {planted}"
        )
        assert sorted(p.name for p in s.raw_dir.iterdir()) == [
            "r0-startup.json",
            "r0-steady.json",
        ]


def test_cleanup_count_keeps_what_its_agents_sent_before_one_died(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counted cleanup whose forked agent 1 dies after it sent its phase frame,
    before its report, keeps its whole raw file, with the storage errors that
    each agent's frame gave: an EBUSY and the two directories it left of agent 0,
    and two EBUSY and the same two directories of agent 1."""
    plant_busy_unlink(monkeypatch, agent1=["f00000005"])
    die_after_frame(monkeypatch, "cleanup", 1)

    s = run_session(
        tmp_path, {"cleanup": True, "cleanup_errors": "count", "agents_per_rank": 2}
    )

    assert (s.code, s.record["error"]["kind"]) == (4, "rank_lost")
    assert re.fullmatch(
        r"agent 1 \(pid \d+\) died with signal 9 in phase cleanup",
        s.record["error"]["message"],
    )
    doc = s.raw("cleanup")
    assert sorted(doc) == [
        "agent_ops",
        "cleanup_faults",
        "cleanup_left",
        "coordinator",
        "cpu",
        "lag_ns",
        "release_ns",
    ]
    assert doc["agent_ops"] == [1, 1]
    assert doc["cleanup_faults"]["faults"] == {"rmdir ENOTEMPTY": 4, "unlink EBUSY": 3}
    assert doc["cleanup_left"] == {
        "files": 3,
        "dirs": 4,
        "first": f"{s.run}/rank0/ws/d0000/f00000003",
    }


def test_steady_keeps_what_its_agents_sent_before_one_died(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steady phase under `share=tree` whose forked agent 1 dies after it sent
    its phase frame, before the report that gives the pauses it planned, keeps a
    raw file of only `lost_edits`, the edits that each agent's frame counted as
    lost to ETXTBSY, one of agent 0 and two of agent 1."""
    current = agent_phase(monkeypatch)
    busy = errno.ETXTBSY
    fail_replaces(monkeypatch, current, "steady", {0: [busy], 1: [busy, busy]})
    die_after_frame(monkeypatch, "steady", 1)

    s = run_session(tmp_path, {"share": "tree", "agents_per_rank": 2})

    assert (s.code, s.record["error"]["kind"]) == (4, "rank_lost")
    assert re.fullmatch(
        r"agent 1 \(pid \d+\) died with signal 9 in phase steady",
        s.record["error"]["message"],
    )
    assert s.raw("steady") == {"lost_edits": 3}


def fail_release(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    """Make each agent's wait for its release into `phase` raise, before the
    phase's first op."""
    wait = agent._await_release

    def failed(
        ctx: RunContext,
        params: AgentSessionParams,
        spec: PhaseSpec,
        t0: int,
        cpus: int,
    ) -> dict[str, int]:
        if spec.name == phase:
            raise RuntimeError(f"release into {phase} failed")
        return wait(ctx, params, spec, t0, cpus)

    monkeypatch.setattr(agent, "_await_release", failed)


def eio_after_first_unlink(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make the first unlink of a tree file by `shutil.rmtree` in each process
    remove it and then raise EIO, and return the names it did that to."""
    real = os.unlink
    met: list[str] = []

    @functools.wraps(real)
    def eio_once(path: Any, *, dir_fd: int | None = None) -> None:
        real(path, dir_fd=dir_fd)
        if dir_fd is not None and path.startswith("f0") and not met:
            met.append(path)
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)

    monkeypatch.setattr(os, "unlink", eio_once)
    return met


@pytest.mark.parametrize("agents", [1, 2])
def test_cleanup_count_that_raises_before_its_first_op_counts_no_earlier_error(
    agents: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counted cleanup whose release wait raises before its first op keeps a raw
    file that counts no storage error, though the cleanup of the episode before
    counted one per agent, in the rank's process and with forked agents."""
    eio_after_first_unlink(monkeypatch)
    fail_release(monkeypatch, "cleanup-1")

    s = run_session(
        tmp_path,
        {
            "cleanup": True,
            "cleanup_errors": "count",
            "episodes": 2,
            "agents_per_rank": agents,
        },
    )

    failed = "release into cleanup-1 failed"
    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    assert s.record["error"]["message"] == (
        failed
        if agents == 1
        else f"agent 0: {failed}; also failed, scenario_error: agent 1: {failed}"
    )
    assert s.raw("cleanup-0")["cleanup_faults"]["faults"] == {"unlink EIO": agents}
    assert s.raw("cleanup-1") == {
        "cleanup_faults": {"estale": 0, "faults": {}},
        "cleanup_left": {
            "files": 10 * agents,
            "dirs": 2 * agents,
            "first": f"{s.run}/rank0/ws/d0000/f00000000",
        },
    }


def test_cleanup_count_keeps_no_raw_file_when_its_agents_never_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counted cleanup whose rank fails to release its forked agents keeps no raw
    file, though the agents' reports of the cleanup before counted one storage
    error each, since no agent reported on this cleanup."""
    eio_after_first_unlink(monkeypatch)
    run_phase, begin = AgentSession.run_phase, workers.Workers.begin
    current = [""]

    def tracked(self: AgentSession, phase: PhaseSpec, *args: Any) -> None:
        current[0] = phase.name
        run_phase(self, phase, *args)

    def failed(self: workers.Workers, rec: Recorder) -> None:
        if current[0] == "cleanup-1":
            raise OSError(errno.ENOBUFS, os.strerror(errno.ENOBUFS))
        begin(self, rec)

    monkeypatch.setattr(AgentSession, "run_phase", tracked)
    monkeypatch.setattr(workers.Workers, "begin", failed)

    s = run_session(
        tmp_path,
        {
            "cleanup": True,
            "cleanup_errors": "count",
            "episodes": 2,
            "agents_per_rank": 2,
        },
    )

    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    assert s.raw("cleanup-0")["cleanup_faults"]["faults"] == {"unlink EIO": 2}
    assert not (s.raw_dir / "r0-cleanup-1.json").exists()


@pytest.mark.parametrize(
    ("errors", "counted"),
    [
        pytest.param("fail", {}, id="fail"),
        pytest.param(
            "count",
            {
                "cleanup_faults": {"estale": 0, "faults": {}},
                "cleanup_left": {"files": 0, "dirs": 0, "first": None},
            },
            id="count",
        ),
    ],
)
def test_cleanup_clean(errors: str, counted: dict[str, Any], tmp_path: Path) -> None:
    """A cleanup that meets no storage error gives the same phases either way, and
    only `count` adds its empty tallies to the raw file."""
    s = run_session(tmp_path, {"cleanup": True, "cleanup_errors": errors})

    assert s.code == 0, s.record["error"]
    assert s.phases() == WAVE
    raw = s.raw("cleanup")
    assert {k: v for k, v in raw.items() if k.startswith("cleanup_")} == counted


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize(
    ("denied", "mode", "faults", "left"),
    [
        pytest.param(
            "d0000",
            0o500,
            {"rmdir ENOTEMPTY": 2, "unlink EACCES": 10},
            {"files": 10, "dirs": 2, "first": "/d0000/f00000000"},
            id="no-write",
        ),
        # The directory cannot be opened, so it counts once and its files do not.
        pytest.param(
            "d0000",
            0o000,
            {"open EACCES": 1, "rmdir ENOTEMPTY": 1},
            {"files": 0, "dirs": 2, "first": "/d0000"},
            id="no-access",
        ),
        # The workspace's parent denies its rmdir, so the empty workspace is left.
        pytest.param(
            "..",
            0o500,
            {"rmdir EACCES": 1},
            {"files": 0, "dirs": 1, "first": ""},
            id="workspace",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_cleanup_count_denied(
    denied: str,
    mode: int,
    faults: dict[str, int],
    left: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A directory whose mode denies its removal stays through a counted cleanup
    and through teardown, which names it on stderr, and the run ends ok. Its
    `workspace` case runs an agent.session job on one rank and took 1.5 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""
    real = AgentSession.run_phase
    held: list[Path] = []

    def deny_then_run(
        self: AgentSession, phase: PhaseSpec, ctx: RunContext, *args: Any
    ) -> None:
        if phase.name == "cleanup":
            held.append(ctx.target / "prism-agent" / ctx.run_id / "rank0" / "ws")
            (held[0] / denied).chmod(mode)
        return real(self, phase, ctx, *args)

    monkeypatch.setattr(AgentSession, "run_phase", deny_then_run)
    try:
        s = run_session(
            tmp_path, {"cleanup": True, "cleanup_errors": "count", "keep": False}
        )
    finally:
        (held[0] / denied).chmod(0o755)

    assert s.code == 0, s.record["error"]
    raw = s.raw("cleanup")
    assert raw["cleanup_faults"]["faults"] == faults
    assert raw["cleanup_left"] == {**left, "first": f"{held[0]}{left['first']}"}
    err = capfd.readouterr().err
    assert f"prism: rank 0 teardown left {s.run}/rank0: [Errno 13] Permission" in err


@pytest.mark.parametrize(
    ("extra", "flipped", "agent"),
    [
        pytest.param({}, "steady", "rank0", id="one"),
        pytest.param({"episodes": 2}, "steady-0", "rank0", id="two"),
        pytest.param(
            {"episodes": 2, "agents_per_rank": 2}, "steady-0", "rank0", id="2-agents"
        ),
        pytest.param(
            {"episodes": 2},
            "steady-1",
            "rank0",
            id="two-last",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            COMMITTED_EPISODES,
            "steady-1",
            "rank0",
            id="two-git-commit",
            marks=needs_git,
        ),
        pytest.param(
            {"episodes": 2, "agents_per_rank": 2},
            "steady-1",
            "rank0",
            id="2-agents-last",
            marks=pytest.mark.integration,
        ),
        # Agent 1's workspace, so a check of only the rank's first agent fails.
        pytest.param(
            {"episodes": 2, "agents_per_rank": 2},
            "steady-1",
            "rank1",
            id="2-agents-second",
        ),
        # op-read runs after op-stat, so a check after the first probe phase or
        # after steady misses the byte.
        pytest.param({"probes": ["read", "stat"]}, "op-read", "rank0", id="probes"),
    ],
)
def test_cleanup_checks_each_workspace_first(
    extra: dict[str, Any],
    flipped: str,
    agent: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `cleanup`, each episode's workspace is checked after its last phase
    before cleanup, steady or the last probe phase, before cleanup removes it and
    the next startup copies it afresh, so a byte flipped there exits 4 with kind
    `verify_mismatch`, naming the file. Its `2-agents-last` and `two-last` cases run
    an agent.session job on one rank and took 1.5 s or more in each of two local
    2-CPU runs, so they run with the integration tests."""
    real = AgentSession.run_phase

    def run_then_flip(
        self: AgentSession, phase: PhaseSpec, ctx: RunContext, *args: Any
    ) -> None:
        real(self, phase, ctx, *args)
        if phase.name == flipped:
            flip_byte(ctx.target / "prism-agent" / ctx.run_id / agent / "ws")

    monkeypatch.setattr(AgentSession, "run_phase", run_then_flip)

    s = run_session(tmp_path, {"cleanup": True, **extra})

    assert (s.code, s.record["error"]["kind"]) == (4, "verify_mismatch")
    assert s.record["error"]["message"] == (
        f"{s.run}/{agent}/ws/d0000/f00000005 differs from the tree with the replayed "
        "edits (blake2b)"
    )


@needs_git
@pytest.mark.parametrize(
    ("extra", "startup", "checkout"),
    [
        pytest.param(
            {**GIT, "cleanup": True, "episodes": 2},
            "startup-1",
            "reset --hard --quiet",
            id="later-uncommitted",
        ),
        pytest.param(
            COMMITTED_EPISODES,
            "startup-0",
            "reset --hard --quiet",
            id="first-committed",
        ),
        pytest.param(
            COMMITTED_EPISODES,
            "startup-1",
            "read-tree --reset -u main",
            id="later-committed",
        ),
    ],
)
def test_git_worktree_startup_checkout(
    extra: dict[str, Any],
    startup: str,
    checkout: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup uses `git read-tree` only in later episodes with `commit=true`."""
    real = AgentSession.run_phase

    def remove_admin_then_run(
        self: AgentSession, phase: PhaseSpec, ctx: RunContext, *args: Any
    ) -> None:
        if phase.name == startup:
            run_dir = ctx.target / "prism-agent" / ctx.run_id
            shutil.rmtree(run_dir / "repo.git" / "worktrees" / "ws")
        real(self, phase, ctx, *args)

    monkeypatch.setattr(AgentSession, "run_phase", remove_admin_then_run)

    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]["kind"]) == (4, "scenario_error")
    assert s.record["error"]["message"].splitlines()[0] == (
        f"git -C {s.run}/rank0/ws {checkout} exited 128"
    )


@pytest.mark.parametrize(
    ("short", "flipped", "code"),
    [
        pytest.param(0, None, 0, id="first-short"),
        pytest.param(1, None, 0, id="last-short"),
        pytest.param(1, "steady-1", 4, id="last-short-flipped"),
    ],
)
def test_cleanup_checks_uneven_episodes(
    short: int,
    flipped: str | None,
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stonewall can end two episodes after different step counts, so with
    `cleanup` each episode's check replays the steps that episode ran: uneven
    episodes pass, and a byte flipped in the short one still names that file."""
    steady, run_phase = AgentSession._steady, AgentSession.run_phase

    def steady_short(
        self: AgentSession,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
        env: Any,
        plans: Any,
        n: int,
        episode: int,
    ) -> tuple[list[int], int]:
        n -= episode == short
        return steady(self, phase, ctx, params, rec, env, plans, n, episode)

    def run_then_flip(
        self: AgentSession, phase: PhaseSpec, ctx: RunContext, *args: Any
    ) -> None:
        run_phase(self, phase, ctx, *args)
        if phase.name == flipped:
            flip_byte(ctx.target / "prism-agent" / ctx.run_id / "rank0" / "ws")

    monkeypatch.setattr(AgentSession, "_steady", steady_short)
    monkeypatch.setattr(AgentSession, "run_phase", run_then_flip)

    s = run_session(tmp_path, {"cleanup": True, "episodes": 2})

    assert s.code == code
    if flipped is None:
        assert s.record["error"] is None
        assert [p for p in s.phases() if p[0].startswith("steady")] == [
            (f"steady-{e}", 2, 8512) if e == short else (f"steady-{e}", 3, 12768)
            for e in (0, 1)
        ]
    else:
        assert s.record["error"]["kind"] == "verify_mismatch"
        assert s.record["error"]["message"] == (
            f"{s.run}/rank0/ws/d0000/f00000005 differs from the tree with the "
            "replayed edits (blake2b)"
        )


@pytest.mark.parametrize(
    ("extra", "phases", "parts"),
    [
        pytest.param(
            {},
            ONE_AGENT,
            [("edit", 3, 6), ("lstat_pass", 3, 30), ("note", 3, 3), ("search", 3, 6)],
            id="pick",
        ),
        pytest.param(
            {"start_method": "hardlink"},
            ONE_AGENT,
            [("edit", 3, 6), ("lstat_pass", 3, 30), ("note", 3, 3), ("search", 3, 6)],
            id="hardlink",
        ),
        # The rank sums its agents' parts.
        pytest.param(
            {"agents_per_rank": 2},
            TWO_AGENTS,
            [("edit", 6, 12), ("lstat_pass", 6, 60), ("note", 6, 6), ("search", 6, 12)],
            id="2-agents",
        ),
        # Each step of 3 agents reads the last notes of 2 peers.
        pytest.param(
            {"agents_per_rank": 3, "peer_reads": 2},
            None,
            [
                ("edit", 9, 18),
                ("lstat_pass", 9, 90),
                ("note", 9, 9),
                ("peer", 9, 18),
                ("search", 9, 18),
            ],
            id="peers",
        ),
        # Files of unequal size, so each edit writes its own file's size; 9942 bytes
        # for seed 0 (measured, Python 3.12.15).
        pytest.param(
            {"size_distribution": "lognormal"},
            [ONE_AGENT[0], ("steady", 3, 9942)],
            [("edit", 3, 6), ("lstat_pass", 3, 30), ("note", 3, 3), ("search", 3, 6)],
            id="lognormal",
        ),
        # Three steps of 10000 scanned, 2000 edited, and 256 noted bytes.
        pytest.param(
            {"search": "scan"},
            [ONE_AGENT[0], ("steady", 3, 36768)],
            [("edit", 3, 6), ("lstat_pass", 3, 30), ("note", 3, 3), ("scan", 3, 30)],
            id="scan",
        ),
        # Under `tree` each step's 2 reads are judged against the tree's versions,
        # timed apart from the reads as the part `read_check`.
        pytest.param(
            {"share": "tree"},
            ONE_AGENT,
            [
                ("edit", 3, 6),
                ("lstat_pass", 3, 30),
                ("note", 3, 3),
                ("read_check", 3, 6),
                ("search", 3, 6),
            ],
            id="tree",
        ),
        # Each step also reads the agent's own notes whole after its append, 256,
        # 512, and 768 bytes.
        pytest.param(
            {"memory_scan": True},
            [ONE_AGENT[0], ("steady", 3, 14304)],
            [
                ("edit", 3, 6),
                ("lstat_pass", 3, 30),
                ("memory_scan", 3, 3),
                ("note", 3, 3),
                ("search", 3, 6),
            ],
            id="memory",
        ),
        # Each step lists d0000 and lstats its 10 files.
        pytest.param(
            {"walk": "readdir"},
            ONE_AGENT,
            [("edit", 3, 6), ("note", 3, 3), ("search", 3, 6), ("walk", 3, 33)],
            id="readdir",
        ),
        # Two directories of 5 files: 2 listings and 10 lstats per step.
        pytest.param(
            {"walk": "readdir_shuffled", "files_per_dir": 5},
            ONE_AGENT,
            [("edit", 3, 6), ("note", 3, 3), ("search", 3, 6), ("walk", 3, 36)],
            id="readdir-shuffled",
        ),
        # The shared directory lists both agents' 20 tagged files, and each agent
        # lstats only its own 10.
        pytest.param(
            {"walk": "readdir", "share": "dir", "agents_per_rank": 2},
            TWO_AGENTS,
            [("edit", 6, 12), ("note", 6, 6), ("search", 6, 12), ("walk", 6, 66)],
            id="readdir-dir-2-agents",
        ),
        # git status adds 0 bytes and replaces a pass that read none.
        pytest.param(
            {**GIT, "git_status": True},
            ONE_AGENT,
            [("edit", 3, 6), ("git_status", 3, 3), ("note", 3, 3), ("search", 3, 6)],
            id="git_status",
            marks=needs_git,
        ),
        # A commit is a `git add` and a `git commit`, and moves no agent bytes.
        pytest.param(
            {**GIT, "commit": True},
            ONE_AGENT,
            [
                ("commit", 3, 6),
                ("edit", 3, 6),
                ("lstat_pass", 3, 30),
                ("note", 3, 3),
                ("search", 3, 6),
            ],
            id="commit",
            marks=needs_git,
        ),
    ],
)
def test_steady_steps(
    extra: dict[str, Any],
    phases: list[tuple[str, int, int]] | None,
    parts: list[tuple[str, int, int]],
    tmp_path: Path,
) -> None:
    """A run passes verify with the ops and bytes of its steps, and its steady raw
    doc sums each part the steps ran, as `[part, n, ops]` sorted by part."""
    s = run_session(tmp_path, extra)

    assert s.code == 0, s.record["error"]
    # Peer reads race the peers' appends, so their bytes are pinned by
    # test_peer_reads instead.
    assert phases is None or s.phases() == phases
    sums = s.raw("steady")["step_part_ns"]
    assert sorted((part, p["n"], p["ops"]) for part, p in sums.items()) == parts
    assert set(sums) <= set(agent.PART_CLASS)
    # Each part's summed ns is a positive integer.
    assert all(type(p["ns"]) is int and p["ns"] > 0 for p in sums.values())


def listings(
    monkeypatch: pytest.MonkeyPatch,
    serve: Callable[[str, list[str]], list[str] | Fault | tuple[list[str], Fault]],
) -> None:
    """Make each steady listing of agent.py return `serve(path, names)`, where
    `names` is what `os.scandir` listed in `path`: the names, a `Fault` for a
    listing that failed at once, or the names returned before a `Fault`."""

    def listing(path: str) -> tuple[list[str], Fault | None]:
        names, fault = listed_names(path)
        if fault is not None:
            return names, fault
        served = serve(path, names)
        if isinstance(served, Fault):
            return [], served
        return served if isinstance(served, tuple) else (served, None)

    monkeypatch.setattr(agent, "listed_names", listing)


@pytest.mark.parametrize(
    ("extra", "rank", "lstats"),
    [
        pytest.param({"iterations": 1}, 0, list(range(10)), id="paths"),
        pytest.param(
            {"walk": "readdir", "iterations": 1},
            0,
            list(range(9, -1, -1)),
            id="readdir",
        ),
        # Seeded by "0:0:walk", whatever order the listing gives.
        pytest.param(
            {"walk": "readdir_shuffled", "iterations": 1, "num_files": 4},
            0,
            [3, 0, 1, 2],
            id="shuffled",
        ),
        # Agent 1 on rank 1 of 2, seeded by "0:1:walk".
        pytest.param(
            {"walk": "readdir_shuffled", "iterations": 1, "num_files": 4},
            1,
            [2, 1, 3, 0],
            id="shuffled-agent-1",
        ),
    ],
)
def test_walk_order(
    extra: dict[str, Any],
    rank: int,
    lstats: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_step_order: StepOrder,
) -> None:
    """A step lstats its files by path in manifest order, `readdir` in the order
    the listing gives, here names in reverse, and `readdir_shuffled` in the order
    seeded for its agent."""
    params = AgentSessionParams.model_validate({**PARAMS, **extra})
    # Rank 0 makes the source tree that rank 1 starts from.
    scenario, ctx = in_step_order(
        [
            functools.partial(set_up, tmp_path, params, r, rank + 1)
            for r in range(rank + 1)
        ]
    )[rank]
    run_phase(scenario, ctx, params, "startup")
    seen: list[str] = []

    def traced_lstat(path: str) -> os.stat_result:
        seen.append(Path(path).name)
        return os.lstat(path)

    listings(monkeypatch, lambda _path, names: sorted(names, reverse=True))
    monkeypatch.setattr(agent, "os", OsWith(lstat=traced_lstat))
    run_phase(scenario, ctx, params, "steady")

    assert seen == [f"f{i:08d}" for i in lstats]


@pytest.mark.parametrize(
    ("extra", "walk_ops", "unlisted", "checks", "error"),
    [
        # The lstat the listing skipped counts in neither check, and a peer's rename
        # may hide a name, so the run passes.
        pytest.param(
            {"walk": "readdir", "share": "tree"},
            32,
            1,
            [["atomic_replace", True, 45, 0], ["no_estale", True, 35, 0]],
            None,
            id="readdir-tree",
        ),
        pytest.param(
            {"walk": "readdir"},
            32,
            1,
            [],
            "{run}/rank0/ws/d0000 left out f00000002",
            id="readdir-private",
        ),
        # Peers' temp files come and go in the listed directory, so the run passes.
        pytest.param(
            {"walk": "readdir", "share": "dir", "start_method": "copy"},
            32,
            1,
            [],
            None,
            id="readdir-dir",
        ),
        pytest.param({"walk": "readdir_shuffled"}, 33, None, [], None, id="shuffled"),
    ],
)
def test_walk_unlisted(
    extra: dict[str, Any],
    walk_ops: int,
    unlisted: int | None,
    checks: list[list[Any]],
    error: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that a listing leaves out counts in `walk_unlisted` under `readdir`,
    which does not lstat it. Under `private`, where no other process changes the
    agent's directory, the steady phase judges it wrong data, which fails the run
    naming the directory and the file once. Under `dir` and `tree` it fails no
    run. `readdir_shuffled` lstats it anyway and has no `walk_unlisted`."""
    dropped = [False]

    def drop_once(_path: str, names: list[str]) -> list[str]:
        if dropped[0]:
            return names
        dropped[0] = True
        return [name for name in names if not name.endswith("f00000002")]

    listings(monkeypatch, drop_once)

    s = run_session(tmp_path, extra)

    if error is None:
        assert s.code == 0, s.record["error"]
    else:
        first = f"agent 0 step 0 listdir {error.format(run=s.run)}"
        message = (
            f"walk=readdir listings of private workspaces left out files, first {first}"
        )
        assert (s.code, s.record["error"]["kind"], s.record["error"]["message"]) == (
            4,
            "verify_mismatch",
            message,
        )
    assert s.checks() == checks
    steady = s.raw("steady")
    assert steady["step_part_ns"]["walk"]["ops"] == walk_ops
    assert steady.get("walk_unlisted") == unlisted


def test_walk_left_out_file_of_a_forked_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `private` each of 2 forked agents' first listing leaves out
    f00000002. Each agent process judges its own listings in the steady phase,
    and its phase frame carries the finding to the rank, so the run fails naming
    agent 0's directory once, the lower agent's first, as the frames arrive in
    agent order."""
    dropped = [False]

    def drop_once(_path: str, names: list[str]) -> list[str]:
        if dropped[0]:
            return names
        dropped[0] = True
        return [name for name in names if not name.endswith("f00000002")]

    listings(monkeypatch, drop_once)

    s = run_session(tmp_path, {"walk": "readdir", "agents_per_rank": 2})

    first = f"agent 0 step 0 listdir {s.run}/rank0/ws/d0000 left out f00000002"
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": "walk=readdir listings of private workspaces left out files, "
            f"first {first}",
            "rank": 0,
            "capability": None,
        },
    )


def test_walk_unlisted_repeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A name that a listing repeats is looked up once and hides no omission: each
    of the 3 steps lists d0000 without f00000002 and with f00000003 three times,
    and lstats the 9 files it listed. Under `tree` the omissions fail no run."""

    def repeat(_path: str, names: list[str]) -> list[str]:
        kept = [name for name in names if name != "f00000002"]
        return [*kept, "f00000003", "f00000003"]

    listings(monkeypatch, repeat)

    s = run_session(tmp_path, {"walk": "readdir", "share": "tree"})

    assert s.code == 0, s.record["error"]
    steady = s.raw("steady")
    assert steady["step_part_ns"]["walk"]["ops"] == 30
    assert steady["walk_unlisted"] == 3


@pytest.mark.parametrize("share", ["private", "tree"])
def test_walk_repeated_entry(
    share: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing that returns f00000003 twice in each of the 3 steps fails the run
    under `private`, naming the first repeat once, and fails no run under
    `tree`."""
    listings(monkeypatch, lambda _path, names: [*names, "f00000003"])

    s = run_session(tmp_path, {"walk": "readdir", "share": share})

    if share == "tree":
        assert (s.code, s.record["error"]) == (0, None)
        return
    first = f"agent 0 step 0 listdir {s.run}/rank0/ws/d0000 repeated f00000003"
    message = (
        f"walk=readdir listings of private workspaces repeated files, first {first}"
    )
    error = s.record["error"]
    assert (s.code, error["kind"], error["message"]) == (4, "verify_mismatch", message)


def test_walk_left_out_and_repeated_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `private` the first listing leaves out f00000002, and each listing of
    the 3 steps returns f00000003 twice. The steady phase's words name the files
    the listings left out, which lead the repeated ones, and verify judges the
    listings no second time."""
    dropped = [False]

    def serve(_path: str, names: list[str]) -> list[str]:
        if not dropped[0]:
            dropped[0] = True
            names = [name for name in names if name != "f00000002"]
        return [*names, "f00000003"]

    listings(monkeypatch, serve)

    s = run_session(tmp_path, {"walk": "readdir"})

    d = f"{s.run}/rank0/ws/d0000"
    lists = "walk=readdir listings of private workspaces"
    left = f"agent 0 step 0 listdir {d} left out f00000002"
    message = f"{lists} left out files, first {left}"
    error = s.record["error"]
    assert (s.code, error["kind"], error["message"]) == (4, "verify_mismatch", message)


@pytest.mark.parametrize(
    ("extra", "steady", "kind", "message", "checks"),
    [
        pytest.param(
            {"share": "tree"},
            ("steady", 2, 8512),
            "io_error",
            (
                "steady faults: listdir ESTALE 1, first agent 0 step 0: listdir of "
                "{run}/shared/ws/d0000 raised ESTALE; 26 of 26 lstats and reads "
                "checked"
            ),
            [["atomic_replace", True, 36, 0], ["no_estale", True, 26, 0]],
            id="tree-counted",
        ),
        pytest.param(
            {},
            None,
            "scenario_error",
            "agent 0 step 0 listdir {run}/rank0/ws/d0000: listdir raised ESTALE",
            [],
            id="private-raises",
        ),
    ],
)
def test_walk_listing_fault(
    extra: dict[str, Any],
    steady: tuple[str, int, int] | None,
    kind: str,
    message: str,
    checks: list[list[Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listing's storage error is judged by no check: under `tree` it is counted,
    fails its step's op, and fails the run after the steady phase as a fault of
    the phase, which leaves the 26 shared reads that the steps judged checked,
    each once though both of the phase's checks judge it, and under `private`
    it fails the step at once, each with exit 4."""
    failed = [False]

    def fail_once(path: str, names: list[str]) -> list[str] | Fault:
        if failed[0]:
            return names
        failed[0] = True
        return Fault("listdir", "ESTALE", path)

    listings(monkeypatch, fail_once)

    s = run_session(tmp_path, {"walk": "readdir", **extra})

    assert (s.code, s.record["error"]["kind"]) == (4, kind)
    assert message.format(run=s.run) in s.record["error"]["message"]
    assert s.phases() == [("startup", 1, 10000), *([steady] if steady else [])]
    assert s.checks() == checks


@pytest.mark.parametrize("repeat", [False, True], ids=["eio", "repeat-then-eio"])
def test_walk_repeat_survives_a_failed_listing(
    repeat: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `private` the first listing returns f00000003 twice before it fails
    with EIO, which fails the step at once and so the steady phase. The repeat
    still fails the run with `verify_mismatch`, the EIO after it. Without a
    repeated name, the EIO alone fails the run."""
    failed = [False]

    def fail_once(path: str, names: list[str]) -> list[str] | tuple[list[str], Fault]:
        if failed[0]:
            return names
        failed[0] = True
        return [*names, "f00000003"] if repeat else names, Fault("listdir", "EIO", path)

    listings(monkeypatch, fail_once)

    s = run_session(tmp_path, {"walk": "readdir"})

    d = f"{s.run}/rank0/ws/d0000"
    eio = f"agent 0 step 0 listdir {d}: listdir raised EIO"
    error = s.record["error"]
    if not repeat:
        assert (s.code, error["kind"], error["message"]) == (4, "scenario_error", eio)
        return
    message = (
        "walk=readdir listings of private workspaces repeated files, first agent 0 "
        f"step 0 listdir {d} repeated f00000003; rank 0 also failed, scenario_error: {eio}"
    )
    assert (s.code, error["kind"], error["message"]) == (4, "verify_mismatch", message)


def test_memory_scan_draws_its_picks_outside_every_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `memory_files`, setup draws which notes files each memory scan reads,
    so no generator is seeded while an op's span is open, and each of the 3 steps
    still reads 1 notes file."""
    recorders: list[Recorder] = []
    in_span: list[object] = []
    init, seed = Recorder.__init__, random.Random.seed

    def keep(self: Recorder, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        recorders.append(self)

    def seen(self: random.Random, a: Any = None, *args: Any, **kwargs: Any) -> None:
        if any(r._open[0] is not None for r in recorders):
            in_span.append(a)
        seed(self, a, *args, **kwargs)

    monkeypatch.setattr(Recorder, "__init__", keep)
    monkeypatch.setattr(random.Random, "seed", seen)

    s = run_session(tmp_path, {"memory_scan": True, "memory_files": 1})

    memory = s.raw("steady")["step_part_ns"]["memory_scan"]["ops"]
    assert (s.code, in_span, memory) == (0, [], 3)


def test_memory_scan_reads_the_notes_files_setup_drew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `memory_files=1` of 2 agents' notes files, each of the 3 steps of each
    agent reads the notes file of the agent its plan drew: agent 0 reads agent
    0's each time, and agent 1 agent 0's twice and then its own (computed, seed
    0)."""
    read = agent._read_checked_and_close
    seen: list[tuple[str, str]] = []

    def logged(path: str, *args: Any) -> Any:
        if "/notes/r" in path:
            seen.append((threading.current_thread().name, path.rsplit("/", 1)[1]))
        return read(path, *args)

    monkeypatch.setattr(agent, "_read_checked_and_close", logged)

    codes, _ = run_thread_ranks(2, tmp_path, {"memory_scan": True, "memory_files": 1})

    assert (codes, sorted(seen)) == (
        {0: 0, 1: 0},
        [
            ("rank0", "r00000.log"),
            ("rank0", "r00000.log"),
            ("rank0", "r00000.log"),
            ("rank1", "r00000.log"),
            ("rank1", "r00000.log"),
            ("rank1", "r00001.log"),
        ],
    )


def test_memory_picks() -> None:
    """Step 0 of agent 1 reads the notes of agents 0 and 3 of 4 when it reads 2, the
    sample a list of their notes files' names would give (measured, Python
    3.12.15)."""
    names = ["r00000.log", "r00001.log", "r00002.log", "r00003.log"]
    assert memory_picks(0, 1, 0, 4, 2) == [0, 3]
    assert random.Random("0:1:0:memory").sample(names, 2) == [names[0], names[3]]


class SharedClock:
    """A fake clock that forked agents share. Each reading moves it 1 ns, so a window
    is never empty, and each `charge_close` moves it `close_ns` more and counts the
    close in `closes`."""

    def __init__(self, close_ns: int) -> None:
        self.close_ns = close_ns
        self._slots = memoryview(mmap.mmap(-1, 16)).cast("q")
        self._lock = multiprocessing.Lock()

    def _add(self, slot: int, n: int) -> int:
        with self._lock:
            value = self._slots[slot]
            self._slots[slot] = value + n
        return value

    def now_ns(self) -> int:
        return self._add(0, 1)

    def charge_close(self) -> None:
        self._add(0, self.close_ns)
        self._add(1, 1)

    @property
    def closes(self) -> int:
        return self._add(1, 0)


@pytest.mark.parametrize(("start_method", "closes"), [("hardlink", 18), ("copy", 38)])
def test_deferred_closes_after_t1(
    start_method: str, closes: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deferred = dict[int, SharedClock]()
    defer_close = RunContext.defer_close

    def record(ctx: RunContext, fd: int) -> None:
        assert isinstance(ctx.clock, SharedClock)
        deferred[fd] = ctx.clock
        defer_close(ctx, fd)

    class CostlyClose:
        def __getattr__(self, name: str) -> Any:
            return getattr(os, name)

        def close(self, fd: int) -> None:
            if fd in deferred:
                # A real 2 ms per close, as an NFS close that flushes takes, keeps
                # an agent closing well past the rank's next `t0` unless the rank
                # waits for it.
                time.sleep(0.002)
                deferred.pop(fd).charge_close()
            os.close(fd)

    monkeypatch.setattr(RunContext, "defer_close", record)
    # Each agent process closes the fds it deferred through the runner's drain,
    # which closes each by `faults.close_fault`.
    monkeypatch.setattr(faults_module, "os", CostlyClose())
    extra = {"agents_per_rank": 2, "durability": "none", "start_method": start_method}
    walls = []
    for clock in (SharedClock(0), SharedClock(1000)):
        s = run_session(tmp_path / str(clock.close_ns), extra, clock=clock)
        assert s.code == 0, s.record["error"]
        walls.append([phase["wall_ns"] for phase in s.record["phases"]])

    # Each of 2 agents defers 3 steps of 2 edit temp files and 1 note, and under
    # `copy` also its 10 workspace files at startup. A close inside any window would
    # add 1000 ns to it.
    assert clock.closes == closes
    assert walls[1] == walls[0]


TREE = {
    **PARAMS,
    "num_files": 1000,
    "total_bytes": 64 * 2**20,
    "size_distribution": "lognormal",
    "tree_profile": "small",
}
"""`PARAMS` with the flat tree's params back at their defaults, on the 13 files of
the test profile `small@1`."""


def install_small(directory: Path, *versions: int) -> None:
    """Install `small_tree_doc` as `small@<v>` for each of `versions`."""
    for v in versions:
        doc = small_tree_doc() | {"version": v}
        (directory / f"small@{v}.json").write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("value", "stored"), [("small", "small@2"), ("small@1", "small@1")]
)
def test_tree_profile_name_normalized(value: str, stored: str, tree_dir: Path) -> None:
    """A name without `@<version>` takes the newest installed version, and the
    record's params hold the version it took."""
    install_small(tree_dir, 1, 2)
    params = AgentSessionParams.model_validate({**TREE, "tree_profile": value})
    assert params.model_dump(mode="json")["tree_profile"] == stored


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            {"tree_profile": "small@2"},
            "tree_profile small@2 is not installed; installed: flat, small@1",
        ),
        (
            {"search_files": 12},
            (
                "search_files + edit_files is 14, above the 13 files of "
                "tree_profile=small@1"
            ),
        ),
        *(
            (
                {param: value},
                (
                    "tree_profile=small@1 sets the files, sizes, and directories of "
                    "the tree; leave num_files, total_bytes, files_per_dir, and "
                    "size_distribution at their defaults"
                ),
            )
            for param, value in [
                ("num_files", 10),
                ("total_bytes", 10000),
                ("files_per_dir", 100),
                ("size_distribution", "fixed"),
            ]
        ),
        (
            {"tree_profile": "flat", "content": "text"},
            "content=text needs a tree_profile, whose tree it fills with source text",
        ),
    ],
)
def test_tree_profile_rules(
    extra: dict[str, Any], message: str, tree_dir: Path
) -> None:
    install_small(tree_dir, 1)
    with pytest.raises(ValidationError) as err:
        AgentSessionParams.model_validate({**TREE, **extra})
    assert [e["msg"] for e in err.value.errors()] == [f"Value error, {message}"]


def test_tree_profile_picks(tree_dir: Path) -> None:
    """Steps and probes pick among the profile's 13 files, and the profile, not
    `num_files` or `total_bytes`, sets the tree, so the record claims no scale
    for either."""
    install_small(tree_dir, 1)
    params = AgentSessionParams.model_validate({**TREE, "probe_ops": 15})
    steps = [agent._plan(params, 0, s) for s in range(3)]
    assert [s.search + [k for k, _ in s.edits] for s in steps] == [
        [4, 10, 7, 5],
        [9, 0, 10, 5],
        [7, 8, 12, 2],
    ]
    assert [k for _, k in probe_picks(params, 0, 1, 1)] == [*range(13), 0, 1]
    scale = workload_for(
        AgentSession(), params, AgentSession().phases(params)
    ).param_scale
    assert (scale["num_files"], scale["total_bytes"], scale["iterations"]) == (
        None,
        None,
        "per_rank",
    )
    flat = AgentSessionParams.model_validate(PARAMS)
    phases = AgentSession().phases(flat)
    assert (
        workload_for(AgentSession(), flat, phases).param_scale["num_files"]
        == "per_rank"
    )


def test_tree_profile_counts_memory(tree_dir: Path, tmp_path: Path) -> None:
    """The 684-byte largest file of `small@1` at seed 29, as pinned by
    `test_small_layout_known_answer`, sets the rank's edit stream and each
    agent's kept reads. The stream holds 16 times that size, and the agent keeps
    two picks of that size plus 1 MiB."""
    install_small(tree_dir, 1)
    s = run_session(tmp_path, {**TREE, "seed": 29, "share": "file"})

    assert (s.code, s.record["status"]) == (0, "ok")
    assert s.raw("startup")["harness"]["preflight"]["memory_need_bytes"] == 69219198


@pytest.mark.parametrize("profile", ["env-venv@1", "repo-small@1"])
def test_tree_files_of_shipped_profiles(profile: str) -> None:
    """The file count that the rules and picks use is the count the profile lays
    out, the site-packages of an env profile included."""
    params = AgentSessionParams.model_validate({"tree_profile": profile})
    assert agent._tree_files(params) == len(reposhape.repo_shape(profile, 0).files)


def children_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have setup make the tree's directories each after its subdirectories, an
    order a set of names may give."""
    tree_dirs = agent._tree_dirs
    monkeypatch.setattr(
        agent, "_tree_dirs", lambda m: sorted(tree_dirs(m), reverse=True)
    )


def test_tree_profile_shared_dirs(
    tree_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile tree, whose files sit at the top and two levels down, runs and
    verifies on 2 ranks in shared directories, which setup makes in any order, and
    rank 1 checks the tree rank 0 built against the profile. A file at the top of
    the tree is tagged in the shared directory itself."""
    install_small(tree_dir, 1)
    children_first(monkeypatch)
    codes, record = run_thread_ranks(2, tmp_path, {**TREE, "share": "dir"})
    assert codes == {0: 0, 1: 0}, record["error"]
    # Each startup copies the tree, whose 13 files hold 3085 bytes.
    assert record["phases"][0]["bytes"] == 2 * 3085
    run = tmp_path / "target/prism-agent" / record["run_id"]
    assert (run / "shared/ws/a00001-.gitignore").stat().st_size == 24


@pytest.mark.integration
def test_tree_profile_scratch(
    tree_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup makes the scratch directories of a profile tree in any order. It runs an
    agent.session job on one rank and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    install_small(tree_dir, 1)
    children_first(monkeypatch)
    (tmp_path / "scratch").mkdir()
    s = run_session(tmp_path, {**TREE, "scratch_target": str(tmp_path / "scratch")})
    assert s.code == 0, s.record["error"]
    assert s.phases()[0][2] == 3085


def test_text_payloads(tree_dir: Path, tmp_path: Path) -> None:
    """Under `content=text` every edit writes the seeded text stream, and verify
    replays the text edits. Files 2, 5, 7, 10, and 12 are those that steps 0 to 2
    edit, as `test_tree_profile_picks` gives, and the tree's text pads them with
    `#` and `-`, which that stream never holds."""
    install_small(tree_dir, 1)
    assert agent._payload(0, 0, 24, "text").tobytes() == b"l.ktwMC  CZNmWhYALG6w7\nB"
    s = run_session(tmp_path, {**TREE, "content": "text"})
    assert s.code == 0, s.record["error"]
    files = reposhape.repo_shape("small@1", 0).files
    for k in (2, 5, 7, 10, 12):
        path, size = files[k]
        data = (s.run / "rank0/ws" / path).read_bytes()
        assert len(data) == size
        assert set(data) <= set(reposhape.TEXT_ALPHABET), path


@needs_copy_file_range
@pytest.mark.parametrize("workspace", ["target", "elsewhere"])
def test_copy_file_range_start_offload_judged_over_startup(
    workspace: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup probe copies one file, so each startup phase judges offload again
    from the node's NFS counters around it: startup copies that moved their bytes
    through the client record `offloaded` false, steady records no judgment, and
    the run still ends ok. With the workspaces on another mount, whose counters
    the job does not read, no phase is judged."""
    from prism_bench.storage.clientstats import ClientReading, NfsOp

    monkeypatch.setattr(workflow, "read_nfs_ops", lambda path: {})
    monkeypatch.setattr(workflow, "check_copy_offload", lambda *args: None)
    # Every phase reads the counters before and after it; each phase's WRITE
    # calls send 1.2 times the tree.
    readings = itertools.cycle([{}, {"WRITE": NfsOp(10, 10, 12000, 0, 0, 0, 0, 0)}])
    monkeypatch.setattr(
        runner, "read_client", lambda mount: ClientReading(next(readings), None)
    )
    extra: dict[str, Any] = {"start_method": "copy_file_range"}
    if workspace == "elsewhere":
        (tmp_path / "ws").mkdir()
        extra["workspace_target"] = str(tmp_path / "ws")

    s = run_session(tmp_path, extra)

    offload = {p["name"]: p["copy_offload"] for p in s.record["phases"]}
    assert (s.code, s.record["status"]) == (0, "ok")
    judged = {
        "copy_calls": 0,
        "copy_errors": 0,
        "write_bytes": 12000,
        "client_share": 1.2,
        "fallback_nodes": [0],
        "offloaded": False,
    }
    expected = judged if workspace == "target" else None
    assert offload == {"startup": expected, "steady": None}


@pytest.mark.parametrize(
    ("fault", "finding", "cause"),
    [
        pytest.param(
            lambda tar: os.truncate(tar, 10240),
            "holds 10240 bytes, not the 20480 that setup wrote",
            "archive ends inside d0000/f00000006",
            id="truncated",
        ),
        pytest.param(
            lambda tar: rewrite(tar, lambda data: bytes(range(256)) * 2 + data[512:]),
            "differs from the archive setup wrote (blake2b)",
            "invalid header",
            id="bad-header",
        ),
        pytest.param(
            lambda tar: os.truncate(tar, 2048),
            "holds 2048 bytes, not the 20480 that setup wrote",
            "[Errno 2] No such file or directory: '{run}/rank0/ws/d0000/f00000001'",
            id="cut-at-header",
        ),
        pytest.param(
            lambda tar: rewrite(tar, lambda data: bytes(len(data))),
            "differs from the archive setup wrote (blake2b)",
            "[Errno 2] No such file or directory: '{run}/rank0/ws/d0000/f00000000'",
            id="zeroed",
        ),
        pytest.param(
            os.unlink,
            "is missing, setup wrote it",
            "[Errno 2] No such file or directory: '{tar}'",
            id="deleted",
        ),
    ],
)
def test_failed_untar_start_reports_wrong_archive_data(
    fault: Callable[[Path], None],
    finding: str,
    cause: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed untar start names the damaged archive and keeps the startup error."""
    before_phase(monkeypatch, "startup", lambda run: fault(run / "source.tar"))

    s = run_session(tmp_path, UNTAR)
    tar = s.run / "source.tar"

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{tar} {finding}; rank 0 also failed, scenario_error: "
            f"{cause.format(run=s.run, tar=tar)}"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param("/rank0/ws/d0000/f00000006", id="member"),
        pytest.param("/source.tar", id="archive"),
    ],
)
def test_failed_untar_start_reports_wrong_archive_data_after_a_failed_close(
    suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A torn archive is still named when a close fails after the extraction error."""
    close_fault = faults_module.close_fault

    def fail_close(fd: int, path: str | Path) -> Fault | None:
        shut = close_fault(fd, path)
        if str(path).endswith(suffix):
            return Fault("close", "EIO", str(path))
        return shut

    def truncate_archive(run: Path) -> None:
        os.truncate(run / "source.tar", 10240)
        monkeypatch.setattr(posix, "close_fault", fail_close)

    before_phase(monkeypatch, "startup", truncate_archive)

    s = run_session(tmp_path, UNTAR)

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/source.tar holds 10240 bytes, not the 20480 that setup wrote; "
            "rank 0 also failed, io_error: archive ends inside d0000/f00000006; "
            f"close of {s.run}{suffix} raised EIO"
        ),
        "rank": 0,
        "capability": None,
    }


def test_failed_untar_start_with_intact_archive_keeps_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untar start with an intact archive reports only the extraction error."""

    def fail_extract(*args: Any) -> NoReturn:
        raise tarfile.ReadError("planted")

    monkeypatch.setattr(agent, "extract_archive", fail_extract)

    s = run_session(tmp_path, UNTAR)

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": "planted",
        "rank": 0,
        "capability": None,
    }


UNTAR_DESCRIPTOR_ERRORS = [
    pytest.param(
        errno.EMFILE,
        "[Errno 24] Too many open files: '{path}'; EMFILE: the client ran out of "
        "file descriptors, a client limit and not a storage error; raise "
        "RLIMIT_NOFILE or fs.file-max",
        id="EMFILE",
    ),
    pytest.param(
        errno.ENFILE,
        "[Errno 23] Too many open files in system: '{path}'; ENFILE: the client ran "
        "out of file descriptors, a client limit and not a storage error; raise "
        "RLIMIT_NOFILE or fs.file-max",
        id="ENFILE",
    ),
]


def fail_first_workspace_file_open(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """Raise `code` when extraction opens the first file in the workspace."""
    real_open = os.open

    def fail_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if str(path).endswith("/rank0/ws/d0000/f00000000"):
            raise OSError(code, os.strerror(code), path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_open)


@pytest.mark.parametrize(("code", "words"), UNTAR_DESCRIPTOR_ERRORS)
def test_failed_untar_start_out_of_descriptors_reports_wrong_archive_data(
    code: int, words: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A torn archive leads the descriptor error that stopped extraction."""

    def truncate_and_fail_open(run: Path) -> None:
        os.truncate(run / "source.tar", 10240)
        fail_first_workspace_file_open(monkeypatch, code)

    before_phase(monkeypatch, "startup", truncate_and_fail_open)

    s = run_session(tmp_path, UNTAR)
    cause = words.format(path=s.run / "rank0/ws/d0000/f00000000")

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/source.tar holds 10240 bytes, not the 20480 that setup wrote; "
            f"rank 0 also failed, scenario_error: {cause}"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(("code", "words"), UNTAR_DESCRIPTOR_ERRORS)
def test_failed_untar_start_out_of_descriptors_with_intact_archive_keeps_its_error(
    code: int, words: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An intact archive leaves the descriptor error as the run's only error."""
    before_phase(
        monkeypatch,
        "startup",
        lambda run: fail_first_workspace_file_open(monkeypatch, code),
    )

    s = run_session(tmp_path, UNTAR)

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": words.format(path=s.run / "rank0/ws/d0000/f00000000"),
        "rank": 0,
        "capability": None,
    }


def test_failed_untar_start_with_damaged_archive_keeps_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untar start that meets EIO reports only that error, even with a torn archive."""

    def fail_extract(*args: Any) -> NoReturn:
        raise OSError(errno.EIO, "planted")

    before_phase(
        monkeypatch, "startup", lambda run: os.truncate(run / "source.tar", 10240)
    )
    monkeypatch.setattr(agent, "extract_archive", fail_extract)

    s = run_session(tmp_path, UNTAR)

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": "[Errno 5] planted",
        "rank": 0,
        "capability": None,
    }


def test_failed_untar_start_with_a_failed_chmod_keeps_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed chmod stays a storage error, even with a torn archive."""
    chmod = os.chmod

    def fail_chmod(path: Any, *args: Any, **kwargs: Any) -> None:
        if "/rank0/ws/" in str(path):
            raise OSError(errno.EIO, "planted", str(path))
        chmod(path, *args, **kwargs)

    def truncate_and_fail_chmod(run: Path) -> None:
        os.truncate(run / "source.tar", 10240)
        monkeypatch.setattr(os, "chmod", fail_chmod)

    before_phase(monkeypatch, "startup", truncate_and_fail_chmod)

    s = run_session(tmp_path, UNTAR)

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "io_error",
        "message": (
            f"extract into {s.run}/rank0/ws: could not change mode: "
            f"[Errno 5] planted: '{s.run}/rank0/ws/d0000/f00000000'"
        ),
        "rank": 0,
        "capability": None,
    }


def test_a_storage_fault_of_the_archive_judgment_stays_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive read fault during judgment follows the startup error."""
    read_and_close = faults_module.read_and_close

    def fail_read(
        path: str | Path,
        read: Callable[[int], Any],
        flags: int = os.O_RDONLY,
        syscall: faults_module.Syscall = "read",
    ) -> tuple[Any, Fault | None]:
        if str(path).endswith("/source.tar"):
            return Fault("read", "EIO", str(path)), None
        return read_and_close(path, read, flags, syscall)

    before_phase(
        monkeypatch, "startup", lambda run: os.truncate(run / "source.tar", 10240)
    )
    monkeypatch.setattr(agent, "read_and_close", fail_read)

    s = run_session(tmp_path, UNTAR)
    tar = s.run / "source.tar"

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": (
            "archive ends inside d0000/f00000006; rank 0 also failed, io_error: "
            f"startup faults: read EIO 1, first startup: read of {tar} raised EIO; "
            "0 of 1 archives checked"
        ),
        "rank": 0,
        "capability": None,
    }


def test_a_failed_close_of_the_archive_judgment_is_a_fault_beside_its_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive judgment keeps what it read when its close fails."""
    read_and_close = faults_module.read_and_close

    def fail_close(
        path: str | Path,
        read: Callable[[int], Any],
        flags: int = os.O_RDONLY,
        syscall: faults_module.Syscall = "read",
    ) -> tuple[Any, Fault | None]:
        got, shut = read_and_close(path, read, flags, syscall)
        if str(path).endswith("/source.tar"):
            return got, Fault("close", "EIO", str(path))
        return got, shut

    before_phase(
        monkeypatch, "startup", lambda run: os.truncate(run / "source.tar", 10240)
    )
    monkeypatch.setattr(agent, "read_and_close", fail_close)

    s = run_session(tmp_path, UNTAR)
    tar = s.run / "source.tar"

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{tar} holds 10240 bytes, not the 20480 that setup wrote; "
            f"startup faults: close EIO 1, first startup: close of {tar} raised EIO; "
            "1 of 1 archives checked; rank 0 also failed, scenario_error: "
            "archive ends inside d0000/f00000006"
        ),
        "rank": 0,
        "capability": None,
    }


@needs_git
def test_a_storage_fault_of_the_object_judgment_stays_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An object read fault during judgment follows the checkout error."""
    broken: list[str] = []
    digest = agent._digest

    def break_object(run: Path) -> None:
        obj = min((run / "repo.git" / "objects").glob("??/*"))
        broken.append(str(obj))
        obj.chmod(0o644)
        flip_byte_at(obj, obj.stat().st_size // 2)

    def fail_digest(path: str) -> tuple[str | None | Fault, Fault | None]:
        if path in broken:
            return Fault("read", "EIO", path), None
        return digest(path)

    before_phase(monkeypatch, "startup", break_object)
    monkeypatch.setattr(agent, "_digest", fail_digest)

    s = run_session(tmp_path, GIT)

    error = s.record["error"]
    assert (s.code, error["kind"], error["rank"]) == (4, "scenario_error", 0)
    [obj] = broken
    assert error["message"].endswith(
        "; rank 0 also failed, io_error: startup faults: read EIO 1, "
        f"first startup: read of {obj} raised EIO; 12 of 13 files checked"
    )


def test_a_raise_in_the_start_judgment_keeps_the_start_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the judgment raises, the startup error still comes first."""
    read_and_close = faults_module.read_and_close

    def fail_open(
        path: str | Path,
        read: Callable[[int], Any],
        flags: int = os.O_RDONLY,
        syscall: faults_module.Syscall = "read",
    ) -> tuple[Any, Fault | None]:
        if str(path).endswith("/source.tar"):
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, f"open of {path} raised EMFILE: planted"
            )
        return read_and_close(path, read, flags, syscall)

    before_phase(
        monkeypatch, "startup", lambda run: os.truncate(run / "source.tar", 10240)
    )
    monkeypatch.setattr(agent, "read_and_close", fail_open)

    s = run_session(tmp_path, UNTAR)
    tar = s.run / "source.tar"

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": (
            "archive ends inside d0000/f00000006; also failed, scenario_error: "
            f"open of {tar} raised EMFILE: planted"
        ),
        "rank": 0,
        "capability": None,
    }


def test_an_internal_error_of_the_start_judgment_is_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An internal error of the start judgment replaces the startup error."""
    read_and_close = faults_module.read_and_close

    def fail_open(
        path: str | Path,
        read: Callable[[int], Any],
        flags: int = os.O_RDONLY,
        syscall: faults_module.Syscall = "read",
    ) -> tuple[Any, Fault | None]:
        if str(path).endswith("/source.tar"):
            raise PrismError(ErrorKind.INTERNAL, "planted")
        return read_and_close(path, read, flags, syscall)

    before_phase(
        monkeypatch, "startup", lambda run: os.truncate(run / "source.tar", 10240)
    )
    monkeypatch.setattr(agent, "read_and_close", fail_open)

    s = run_session(tmp_path, UNTAR)

    assert s.code == 70
    assert s.record["error"] == {
        "kind": "internal",
        "message": (
            "planted; also failed, scenario_error: archive ends inside d0000/f00000006"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(GIT, id="git", marks=[needs_git, pytest.mark.integration]),
        pytest.param(UNTAR, id="untar"),
    ],
)
def test_startup_with_intact_inputs_passes(
    extra: dict[str, Any], tmp_path: Path
) -> None:
    """With intact inputs, both git and untar starts finish without an error.
    The git case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    s = run_session(tmp_path, extra)

    assert (s.code, s.record["error"]) == (0, None)


def test_untar_start_attribute_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chmod that the storage fails on a file an `untar` start extracted fails
    the run with `io_error`, where tarfile's default would log it."""
    real = os.chmod

    def eio(path: Any, *args: Any, **kwargs: Any) -> None:
        if "/ws/" in os.fsdecode(path):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real(path, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", eio)

    s = run_session(tmp_path, {"keep": False, **UNTAR})

    error = s.record["error"]
    assert (s.code, s.record["status"], error["kind"]) == (4, "failed", "io_error")
    assert "could not change mode" in error["message"]
    assert "Errno 5" in error["message"]


@pytest.mark.parametrize(
    ("extra", "suffix"),
    [
        pytest.param({"start_method": "copy"}, "/rank0/ws/d0000/f00000000", id="copy"),
        pytest.param(
            {"start_method": "hardlink"}, "/rank0/ws/d0000/f00000000", id="hardlink"
        ),
        pytest.param(
            {"start_method": "reflink"}, "/rank0/ws/d0000/f00000000", id="reflink"
        ),
        pytest.param(
            {"start_method": "copy_file_range"},
            "/rank0/ws/d0000/f00000000",
            id="copy_file_range",
            marks=needs_copy_file_range,
        ),
        pytest.param({"share": "dir"}, "/src/d0000/f00000000", id="dir"),
    ],
)
def test_failed_copy_start_reports_a_missing_source_file(
    extra: dict[str, Any], suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed copy start names the missing source file before the startup error."""
    before_phase(
        monkeypatch, "startup", lambda run: (run / "src/d0000/f00000000").unlink()
    )

    s = run_session(tmp_path, extra)
    if s.record["error"]["capability"] == "reflink":
        pytest.skip(s.record["error"]["message"])

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/src/d0000/f00000000 is missing, the tree manifest lists it; "
            "rank 0 also failed, scenario_error: [Errno 2] No such file or directory: "
            f"'{s.run}{suffix}'"
        ),
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_with_intact_source_keeps_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed copy start reports only the startup error when the source is intact."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    monkeypatch.setattr(agent, "copy_tree", fail_copy)

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": "[Errno 2] planted",
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_reports_a_missing_file_of_the_source_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed copy start judges the tree that `source_dir` names and names its missing
    file there."""
    tree = tmp_path / "tree"
    before_phase(
        monkeypatch, "startup", lambda run: (tree / "d0000/f00000000").unlink()
    )

    s = run_session(tmp_path, {"source_dir": str(tree)})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{tree}/d0000/f00000000 is missing, the tree manifest lists it; "
            "rank 0 also failed, scenario_error: [Errno 2] No such file or directory: "
            f"'{s.run}/rank0/ws/d0000/f00000000'"
        ),
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_with_an_intact_source_dir_keeps_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed copy start reports only the startup error when the tree that
    `source_dir` names is intact."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    monkeypatch.setattr(agent, "copy_tree", fail_copy)

    s = run_session(tmp_path, {"source_dir": str(tmp_path / "tree")})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": "[Errno 2] planted",
        "rank": 0,
        "capability": None,
    }


def test_a_storage_fault_of_the_source_judgment_stays_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source read fault during judgment follows the startup error."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    monkeypatch.setattr(agent, "copy_tree", fail_copy)
    fail_on_call(
        monkeypatch,
        workflow,
        "read_digest_and_close",
        4,
        "fault",
        lambda p: "/src/" in p,
    )

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": (
            "[Errno 2] planted; rank 0 also failed, io_error: "
            "startup faults: read EIO 1, first startup: read of "
            f"{s.run}/src/d0000/f00000003 raised EIO; 9 of 10 source files checked"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("plant", "fault"),
    [
        pytest.param(
            lambda run, monkeypatch: fail_scan(monkeypatch, "src", ("walk_kept",)),
            "listdir EIO 1, first startup: listdir of {run}/src raised EIO",
            id="listing",
        ),
        pytest.param(
            lambda run, monkeypatch: untyped_scan(
                monkeypatch, lambda p: p == str(run / "src"), {"d0000"}
            ),
            "stat EIO 1, first startup: stat of {run}/src/d0000 raised EIO",
            id="stat",
        ),
    ],
)
def test_a_walk_fault_of_the_source_judgment_names_the_startup(
    plant: Plant, fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing or stat fault of the source judgment's walk names the startup
    as its reader."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    monkeypatch.setattr(agent, "copy_tree", fail_copy)
    before_phase(monkeypatch, "startup", lambda run: plant(run, monkeypatch))

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": (
            "[Errno 2] planted; rank 0 also failed, io_error: startup faults: "
            f"{fault.format(run=s.run)}; 10 of 10 source files checked"
        ),
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_with_a_storage_error_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy start that meets EIO keeps only that error, even with a missing
    source file."""

    def fail_copy(*args: Any) -> NoReturn:
        raise OSError(errno.EIO, "planted")

    before_phase(
        monkeypatch, "startup", lambda run: (run / "src/d0000/f00000000").unlink()
    )
    monkeypatch.setattr(agent, "copy_tree", fail_copy)

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": "[Errno 5] planted",
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_reports_a_source_file_gone_during_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source judgment names a file gone when the copy opens it, before
    the copy's io_error. The copy raises that io_error from ENOENT."""
    place_file = workflow.place_file

    def remove_then_place(src: str, *args: Any, **kwargs: Any) -> int:
        if src.endswith("/src/d0000/f00000001"):
            os.unlink(src)
        return place_file(src, *args, **kwargs)

    monkeypatch.setattr(workflow, "place_file", remove_then_place)

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/src/d0000/f00000001 is missing, the tree manifest lists it; "
            f"rank 0 also failed, io_error: copy of {s.run}/src/d0000/f00000001 "
            f"gave [Errno 2] No such file or directory: '{s.run}/src/d0000/f00000001'"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"share": "tree"}, id="tree"),
        pytest.param({"share": "file"}, id="file"),
        pytest.param(GIT, id="git_worktree", marks=needs_git),
    ],
)
def test_failed_start_that_copies_no_source_keeps_its_error(
    extra: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `tree` and `file`, whose start copies nothing, and under `git_worktree`,
    whose start checks out the repository, a failed start keeps its error over a
    missing source file."""

    def fail_read(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    before_phase(
        monkeypatch, "startup", lambda run: (run / "src/d0000/f00000000").unlink()
    )
    monkeypatch.setattr(agent, "_read_whole", fail_read)

    s = run_session(tmp_path, extra)

    assert s.code == 4
    assert s.record["failed_phase"]["name"] == "startup"
    assert s.record["error"] == {
        "kind": "scenario_error",
        "message": "[Errno 2] planted",
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_of_setup_rank_1_reports_a_missing_source_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing source file fails both copy starts with the setup rank's finding."""
    run_phase = AgentSession.run_phase
    lock = threading.Lock()
    planted = False

    def fault_then_run(
        self: AgentSession,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
    ) -> None:
        nonlocal planted
        if phase.name == "startup":
            with lock:
                if not planted:
                    run = ctx.target / "prism-agent" / ctx.run_id
                    (run / "src/d0000/f00000000").unlink()
                    planted = True
        run_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(AgentSession, "run_phase", fault_then_run)

    codes, record = run_thread_ranks(2, tmp_path, {"setup_rank": 1})

    assert codes == {0: 4, 1: 4}
    error = record["error"]
    assert error["kind"] == "verify_mismatch"
    assert error["rank"] == 1
    run = tmp_path / "target" / "prism-agent" / record["run_id"]
    assert error["message"].split("; ")[0] == (
        f"{run}/src/d0000/f00000000 is missing, the tree manifest lists it"
    )


def test_a_raise_in_the_source_judgment_keeps_its_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing source file still leads when the next source read raises."""
    before_phase(
        monkeypatch, "startup", lambda run: (run / "src/d0000/f00000000").unlink()
    )
    fail_on_call(
        monkeypatch,
        workflow,
        "read_digest_and_close",
        2,
        "EMFILE",
        lambda p: "/src/" in p,
    )

    s = run_session(tmp_path, {})

    error = s.record["error"]
    assert (s.code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0)
    assert error["message"].startswith(
        f"{s.run}/src/d0000/f00000000 is missing, the tree manifest lists it; "
        "rank 0 also failed, scenario_error: "
    )
    assert error["message"].endswith(
        "; also failed, scenario_error: open of "
        f"{s.run}/src/d0000/f00000001 {EMFILE_WORDS}"
    )


def test_failed_copy_start_reports_a_changed_source_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed copy start names the changed source file before the startup error."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    before_phase(
        monkeypatch, "startup", lambda run: flip_byte_at(run / "src/d0000/f00000000")
    )
    monkeypatch.setattr(agent, "copy_tree", fail_copy)

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/src/d0000/f00000000 differs from the tree manifest (blake2b); "
            "rank 0 also failed, scenario_error: [Errno 2] planted"
        ),
        "rank": 0,
        "capability": None,
    }


def test_failed_copy_start_reports_an_unlisted_source_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed copy start names a source file that the tree manifest does not list
    before the startup error."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    def add_unlisted(run: Path) -> None:
        (run / "src/d0000/zz-extra").write_bytes(b"x")

    before_phase(monkeypatch, "startup", add_unlisted)
    monkeypatch.setattr(agent, "copy_tree", fail_copy)

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/src/d0000/zz-extra is not in the tree manifest; "
            "rank 0 also failed, scenario_error: [Errno 2] planted"
        ),
        "rank": 0,
        "capability": None,
    }


def test_a_failed_close_of_the_source_judgment_is_a_fault_beside_its_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source judgment still judges a file whose close fails, and the close
    counts as a fault beside its finding."""

    def fail_copy(*args: Any) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "planted")

    def fail_close(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = faults_module.read_digest_and_close(path)
        if str(path).endswith("/src/d0000/f00000003"):
            return got, Fault("close", "EIO", str(path))
        return got, shut

    before_phase(
        monkeypatch, "startup", lambda run: flip_byte_at(run / "src/d0000/f00000003")
    )
    monkeypatch.setattr(agent, "copy_tree", fail_copy)
    monkeypatch.setattr(workflow, "read_digest_and_close", fail_close)

    s = run_session(tmp_path, {})

    assert s.code == 4
    assert s.record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{s.run}/src/d0000/f00000003 differs from the tree manifest (blake2b); "
            "startup faults: close EIO 1, first startup: close of "
            f"{s.run}/src/d0000/f00000003 raised EIO; 10 of 10 source files checked; "
            "rank 0 also failed, scenario_error: [Errno 2] planted"
        ),
        "rank": 0,
        "capability": None,
    }


def reverse_tree(self: AgentSession, monkeypatch: pytest.MonkeyPatch) -> None:
    # No step edits a file, so the tree files hold the manifest's bytes in any order.
    files = self._manifest.files[::-1]
    self._manifest = self._manifest.model_copy(update={"files": files})


def reverse_objects(self: AgentSession, monkeypatch: pytest.MonkeyPatch) -> None:
    self._objects = dict(reversed(self._objects.items()))


def reverse_appends(self: AgentSession, monkeypatch: pytest.MonkeyPatch) -> None:
    # The records sent to each file stay the same multiset in either order.
    plan = AgentSession._probe_plan

    def reversed_plan(self: AgentSession, *args: Any) -> Any:
        got = plan(self, *args)
        return got._replace(targets=got.targets[::-1], records=got.records[::-1])

    monkeypatch.setattr(AgentSession, "_probe_plan", reversed_plan)


def tree_files(root: str) -> Callable[[AgentSession, Path], list[str]]:
    def files(self: AgentSession, run: Path) -> list[str]:
        return [f"{run}/{root}/{f.path}" for f in self._manifest.files]

    return files


def tear_file(path: Path) -> None:
    with open(path, "ab") as fh:
        fh.write(b"t" * 100)


class KeepSite(NamedTuple):
    """One verify check that reads `items` in order through the `agent` module's
    `helper`, after the phase `stage` or in verify, `says` of the first planted
    file it read, `{first}`, how `reverse` reverses the order of its reads, and
    for a check of a property `counts`, its `<violations> of <events>` in the
    record's words when its reads run in order and when they run reversed."""

    extra: dict[str, Any]
    stage: str
    helper: str
    items: Callable[[AgentSession, Path], list[str]]
    plant: Callable[[Path], None]
    says: str
    reverse: Callable[[AgentSession, pytest.MonkeyPatch], None]
    counts: tuple[str, str] = ("", "")


NO_EDITS = {"edit_files": 0}
KEEP_SITES = {
    "workspace": KeepSite(
        NO_EDITS,
        "verify",
        "_digest",
        tree_files("rank0/ws"),
        flip_byte_at,
        "{first} differs from the tree with the replayed edits (blake2b)",
        reverse_tree,
    ),
    "episode": KeepSite(
        {**NO_EDITS, "episodes": 2, "cleanup": True},
        "steady-0",
        "_digest",
        tree_files("rank0/ws"),
        flip_byte_at,
        "{first} differs from the tree with the replayed edits (blake2b)",
        reverse_tree,
    ),
    "objects": KeepSite(
        {**NO_EDITS, **GIT},
        "verify",
        "_digest",
        lambda self, _: list(self._objects),
        truncate_object,
        "{first} differs from the object git wrote in setup (blake2b)",
        reverse_objects,
    ),
    "shared": KeepSite(
        {**NO_EDITS, "share": "tree"},
        "verify",
        "_read_shared_file",
        tree_files("shared/ws"),
        flip_byte_at,
        "{first} matches no version of the tree or of its group's "
        "replayed edits (blake2b)",
        reverse_tree,
    ),
    "appends": KeepSite(
        {
            **NO_EDITS,
            "share": "tree",
            "probes": ["append"],
            "files_per_dir": 2,
            "probe_ops": 12,
        },
        "verify",
        "read_whole_and_close",
        lambda _, run: [f"{run}/shared/ws/d000{d}/.p-append" for d in range(5)],
        tear_file,
        "append_atomic violated {counts}, first {first}",
        reverse_appends,
        # The 12 records sent less the 2 in the file whose read raises, which
        # reversed is a planted file.
        ("2 of 10", "1 of 10"),
    ),
}


def said(site: KeepSite, first: str, reverse: bool = False) -> str:
    """Return what `site` says of `first` when its reads run in order, or reversed
    with `reverse`."""
    return site.says.format(first=first, counts=site.counts[reverse])


def keep_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: KeepSite,
    kind: str,
    planted: bool = True,
    reverse: bool = False,
) -> tuple[Session, list[str], list[str]]:
    """Run `agent.session` with `site.extra`, and once its phase `site.stage` or
    verify starts, plant damage in the second and the second-to-last of the
    site's files when `planted`, reverse their read order when `reverse`, and make
    the read of the last file read fail as `kind` says of `fail_on_call`, or none
    for `kind` "none". Return the session, the damaged files, and the site's
    files in the order verify read them."""
    damaged: list[str] = []
    read: list[list[str]] = []

    def arm(self: AgentSession, ctx: RunContext) -> None:
        items = site.items(self, ctx.target / "prism-agent" / ctx.run_id)
        damaged.extend([items[1], items[-2]] if planted else [])
        for path in damaged:
            site.plant(Path(path))
        if reverse:
            site.reverse(self, monkeypatch)
        n = 0 if kind == "none" else len(items)
        wanted = set(items)
        read.append(
            fail_on_call(monkeypatch, agent, site.helper, n, kind, wanted.__contains__)
        )

    if site.stage == "verify":
        verify = AgentSession.verify

        def arm_then_verify(
            self: AgentSession, ctx: RunContext, params: AgentSessionParams
        ) -> None:
            arm(self, ctx)
            verify(self, ctx, params)

        monkeypatch.setattr(AgentSession, "verify", arm_then_verify)
    else:
        phase_run = AgentSession.run_phase

        def run_then_arm(
            self: AgentSession, phase: PhaseSpec, ctx: RunContext, *args: Any
        ) -> None:
            phase_run(self, phase, ctx, *args)
            if phase.name == site.stage:
                arm(self, ctx)

        monkeypatch.setattr(AgentSession, "run_phase", run_then_arm)
    s = run_session(tmp_path, site.extra)
    return s, damaged, read[0] if read else []


@pytest.mark.parametrize("reverse", [False, True], ids=["in-order", "reversed"])
@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    "site",
    [
        pytest.param("workspace", id="workspace"),
        pytest.param("episode", id="episode"),
        pytest.param(
            "objects", id="objects", marks=[needs_git, pytest.mark.integration]
        ),
        pytest.param("shared", id="shared"),
        pytest.param("appends", id="appends"),
    ],
)
def test_verify_keeps_a_mismatch_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    kind: str,
    reverse: bool,
) -> None:
    """Two files differ and a later verify read of the same check raises, for
    EMFILE, ENFILE, a raised EIO, or a bug, and the run still fails with
    `verify_mismatch` naming the first damaged file that check read, with the
    raise after it, in either read order: an agent's workspace in verify or
    after an episode, the objects git wrote, the shared tree, and the shared
    append files. Its `objects` cases run with the integration tests, since its
    `objects-EMFILE-in-order` case starts git children and took 1.5 s or more in each
    of two local 2-CPU runs."""
    s, damaged, read = keep_session(
        tmp_path, monkeypatch, KEEP_SITES[site], kind, reverse=reverse
    )

    first = min(damaged, key=read.index)
    message = s.record["error"]["message"]
    assert (s.code, s.record["error"]["kind"]) == (4, "verify_mismatch")
    assert first == damaged[1 if reverse else 0]
    assert message.startswith(said(KEEP_SITES[site], first, reverse)), message
    assert later_words(kind, read[-1]) in message


@pytest.mark.parametrize(
    ("planted", "kind", "want"),
    [
        pytest.param(False, "none", (0, None, None), id="healthy"),
        pytest.param(
            False, "EMFILE", (4, "scenario_error", "raised EMFILE"), id="emfile"
        ),
        pytest.param(
            False, "ENFILE", (4, "scenario_error", "raised ENFILE"), id="enfile"
        ),
        pytest.param(
            False, "EIO", (4, "scenario_error", "Input/output error"), id="eio"
        ),
        pytest.param(
            False, "bug", (4, "scenario_error", "bug while reading"), id="bug"
        ),
        pytest.param(True, "none", (4, "verify_mismatch", None), id="damaged"),
        pytest.param(
            True,
            "fault",
            (4, "verify_mismatch", "read EIO 1"),
            id="damaged-then-fault",
        ),
        pytest.param(False, "fault", (4, "scenario_error", "read EIO 1"), id="fault"),
    ],
)
@pytest.mark.parametrize("site", ["workspace", "shared"])
def test_verify_outcome_without_a_mismatch_and_a_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    planted: bool,
    kind: str,
    want: tuple[int, str | None, str | None],
) -> None:
    """A healthy session passes, a raise of the last read of an agent's workspace
    or of the shared tree with no file damaged keeps its own kind, damage alone
    fails with `verify_mismatch` naming the first damaged file, and a read that
    returns its EIO counts as a fault, after the mismatch when a file differed."""
    s, damaged, _ = keep_session(
        tmp_path, monkeypatch, KEEP_SITES[site], kind, planted=planted
    )

    error = s.record["error"] or {}
    assert (s.code, error.get("kind")) == want[:2], error
    assert want[2] is None or want[2] in error["message"], error
    assert not damaged or damaged[0] in error["message"], error


@needs_git
@pytest.mark.parametrize("kind", ["EMFILE", "bug"])
def test_verify_keeps_a_mismatch_through_a_raised_commit_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Two files of an agent's workspace differ, and its commit check then raises
    as a git child out of pipe descriptors raises, an `OSError` that is no
    `PrismError`, or as a bug, and the run still fails with `verify_mismatch`
    naming the first damaged file, with the raise after it."""

    def commits(self: AgentSession, g: int, n: int, check: Any) -> None:
        if kind == "EMFILE":
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        raise RuntimeError("bug in the commit check")

    monkeypatch.setattr(AgentSession, "_verify_commits", commits)
    site = KEEP_SITES["workspace"]
    site = site._replace(extra={**site.extra, **GIT, "commit": True})
    s, damaged, read = keep_session(tmp_path, monkeypatch, site, "none")

    first = min(damaged, key=read.index)
    message = s.record["error"]["message"]
    assert (s.code, s.record["error"]["kind"]) == (4, "verify_mismatch")
    assert message.startswith(said(site, first)), message
    assert ("Too many open files" if kind == "EMFILE" else "bug in the") in message


def test_cleanup_verify_keeps_an_entry_a_cut_listing_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workspace listing that returns an entry after cleanup, then fails with
    EIO, fails the run with `verify_mismatch` naming the entry, with the EIO
    after it. The workspace is judged, so the workspace and the files that
    verify read, the source's 10 and the notes file, are all checked, and the
    EIO counts as a fault beside them."""
    real = agent.AgentSession._verify_removed

    def planted(self: agent.AgentSession, g: int, run: Any) -> None:
        ws = Path(self._roots.workspace, f"rank{g}", "ws")
        (ws / "d0000").mkdir(parents=True)
        with pytest.MonkeyPatch.context() as m:
            cut_scan(m, lambda p: p == str(ws), ["d0000"])
            real(self, g, run)

    monkeypatch.setattr(agent.AgentSession, "_verify_removed", planted)

    s = run_session(tmp_path, {"cleanup": True})

    ws = f"{s.run}/rank0/ws"
    assert (s.code, s.record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{ws} is left after cleanup, holding d0000; verify faults: "
            f"listdir EIO 1, first verify: listdir of {ws} raised EIO; 11 of 11 "
            "files, 1 of 1 workspaces checked",
            "rank": 0,
            "capability": None,
        },
    )


def test_exists_listed_keeps_a_name_a_cut_listing_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name that a listing returned before it failed exists, and a name it did
    not return stays unknown, so it is not found."""
    for name in ("m", "z"):
        (tmp_path / name).write_bytes(b"")
    cut_scan(monkeypatch, lambda p: p == str(tmp_path), ["m"])
    monkeypatch.setattr(os.path, "exists", lambda _: False)

    assert [exists_listed(str(tmp_path / n)) for n in ("m", "z")] == [True, False]
