# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Hypothesis profiles, picked with `HYPOTHESIS_PROFILE`: `default` (100 examples, the
240 s unit gate), `thorough` (2,000, its own CI job), and `long` (100,000, by hand).
The `beds` fixture brings up the beds of `tools/testbeds.sh`, with 512 MiB loop-backed
ext4 and xfs, by filesystem, and `ext4` gives the ext4 one. Both skip when
`sudo -n true` exits nonzero, or fail instead when `PRISM_TEST_REQUIRE_BEDS` is
nonempty. Its teardown, `beds_down`, fails with the exit code and stderr of
`testbeds.sh down`.
`XDG_CACHE_HOME` points at a session temp dir. Two
src constants shrink for the session: a thread rank's dial retry and the seeded pool
of `data.*` scenarios. `sync_filesystems` fsyncs each file it is given and the
runner's `baseline_sync` opens and syncs nothing, unless a test takes the
`real_syncfs` fixture. The session runs under umask 022. A test that
runs git takes the `git_env` fixture, and one that runs `prism env` but reads none
of its tool facts takes `empty_path`. Every test can import the eval scorer `score`,
whose `copy_source` copies the package tree. The `think_dir` and `tree_dir` fixtures
give the think and tree profile loaders an empty directory in place of the packaged
one. The `forked` fixture lists the workers a test forks. After each test the
autouse `_release_ports` fixture closes the port claims of `support.ranks.free_port`,
and while it runs the autouse `_integration_marker` fixture tells `support.ranks`
whether it carries the `integration` marker. The autouse `_fresh_fd_limit_start`
fixture sets the soft `RLIMIT_NOFILE` that `raise_fd_limit` raises from to the one
the test process started with, before and after each test, so no test's raise adds
to another's and no faked limit outlives its test.
On Python 3.10 and 3.11, `support.thread_starts` makes each `Thread.start` under a
trace function, such as coverage's, wait until the new thread has installed it.
Before the first test of each process the autouse `_node_started` fixture starts the
node process of `support.fake_dom` without waiting for an answer. Before and after
each test the autouse `_fresh_scenario_classes` fixture clears the cache of
`load_scenario`, so a class that one test registered under a name never answers for
another test's class of that name. At the start of the teardown of each test whose
environment points `FAKE` at a state of `tests/support/fakeslurm`, before any
fixture tears down, `pytest_runtest_teardown` ends each held job the test left
there and kills each job that runs, except one that starts during that teardown,
and `FAKE_OWNER` names the session's process, so a held fake job also ends once the
session has exited, when no teardown ran.
`PRISM_TEST_SHARD=k/n` runs shard k of n of the collected tests, as
`support.shards` splits them. The cyclic GC stays off while the session collects
and is back in its earlier state before the first test runs."""

import contextlib
import gc
import json
import os
import resource
import signal
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import settings
from support import ranks, shards, thread_starts

import prism_bench.runner
import prism_bench.scenarios.data
from prism_bench.dist import comm as comm_module
from prism_bench.scenarios import load_scenario
from prism_bench.storage import cache
from prism_bench.storage.cache import Cursor
from prism_bench.storage.faults import Fault, retry_listed

TESTBEDS = Path(__file__).resolve().parents[1] / "tools" / "testbeds.sh"
_STARTING_SOFT_NOFILE = resource.getrlimit(resource.RLIMIT_NOFILE)[0]

# `PRISM_TEST_NO_TORCH=1` hides an installed torch from the session, as a venv without
# torch does, so no thread that torch starts runs in a process that later forks a
# test's workers. Forked children of such a process crashed with SIGSEGV under the
# floor-check job's torch 2.12.
if os.environ.get("PRISM_TEST_NO_TORCH"):
    sys.modules["torch"] = None  # type: ignore[assignment]
sys.path.append(str(Path(__file__).resolve().parent / "agent_evals"))

# A per-example deadline only measures runner load here, so it is off.
settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile("thorough", max_examples=2_000, deadline=None)
settings.register_profile("long", max_examples=100_000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
thread_starts.wait_for_trace_installs()


def pytest_itemcollected(item: pytest.Item) -> None:
    """Keep every collected test, also those that `-m` and `-k` deselect, in
    `shards.EVERY`."""
    item.config.stash.setdefault(shards.EVERY, []).append(item)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown() -> None:
    """Before any fixture of a test tears down, so while the `FAKE` that the test set
    still holds, drop each job entry of that fakeslurm state, which ends a held job
    without running it, and kill the group of each job that ran. A hook, not a
    fixture, so the test's fixtures tear down in their own order. It raises
    nothing, since a raise here would skip pytest's own teardown of the test's
    fixtures, which would then tear down only later."""
    if (fake := os.environ.get("FAKE")) is None:
        return
    state = Path(fake) / "state"
    for job in state.glob("jobs/*"):
        with contextlib.suppress(OSError):
            job.unlink()
    for pgid in state.glob("*.pgid"):
        with contextlib.suppress(OSError, ValueError):
            os.killpg(int(pgid.read_text()), signal.SIGKILL)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep the tests of shard k of n, after `-m` and `-k` have deselected theirs."""
    config.stash[shards.COLLECTED] = list(items)
    # Each xdist worker collects, and the controller does not, so every worker reads
    # the value before it leaves the environment.
    value = config.stash[shards.SHARD] = os.environ.pop("PRISM_TEST_SHARD", None)
    if value is None:
        return
    try:
        keep, drop = shards.split(items, value)
    except ValueError as e:
        raise pytest.UsageError(f"PRISM_TEST_SHARD: {e}") from None
    config.hook.pytest_deselected(items=drop)
    items[:] = keep


@pytest.hookimpl(wrapper=True)
def pytest_collection() -> Generator[None, object, object]:
    """Keep the cyclic GC off while the session collects, and give it back its earlier
    state after, also when collection raises. Every xdist worker of a CI unit shard
    collects the whole suite before its first test, and each full GC pass walks
    every object made so far."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return (yield)
    finally:
        if was_enabled:
            gc.enable()


@pytest.fixture(autouse=True, scope="session")
def _cache_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep the deploy records `prism remote deploy` writes out of ~/.cache."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache")))
        yield


@pytest.fixture(autouse=True, scope="session")
def _fake_slurm_owner() -> Iterator[None]:
    """Name this process in `FAKE_OWNER`, so a job of `tests/support/fakeslurm` that a
    hold keeps pending ends once this process has exited."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FAKE_OWNER", str(os.getpid()))
        yield


@pytest.fixture(autouse=True, scope="session")
def _fast_dial_retry() -> Iterator[tuple[float, float]]:
    """Shorten dial retries and yield the shipped start and cap in seconds."""
    from prism_bench.dist import comm

    shipped = (comm._RETRY_S, comm._RETRY_MAX_S)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(comm, "_RETRY_S", 0.002)
        patch.setattr(comm, "_RETRY_MAX_S", 0.05)
        yield shipped


@pytest.fixture(autouse=True, scope="session")
def _node_started() -> None:
    """Start node in this setup and wait for no answer, so node can load while the
    tests before the first page test run. The OSError of a `PRISM_NODE` that names
    no executable, or of a node that cannot start, is left to each test that calls
    node."""
    try:
        from support import fake_dom

        fake_dom.start()
    except OSError:
        return


@pytest.fixture(autouse=True, scope="session")
def _small_data_pool() -> Iterator[None]:
    """Each `data.*` setup fills a 64 MiB seeded pool. Files take their blocks from
    the pool at block offsets, so a 1 MiB pool gives the same bytes below 1 MiB,
    and writes and verify share the one pool above it. The patch applies only
    inside the pytest process; a child process still uses the 64 MiB pool."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("prism_bench.scenarios.data.POOL_TARGET", 2**20)
        yield


# Every module that binds `sync_filesystems` by name.
SYNCING_MODULES = (cache, prism_bench.scenarios.data, prism_bench.runner)
REAL_SYNC_FILESYSTEMS = cache.sync_filesystems
REAL_BASELINE_SYNC = cache.baseline_sync


def _open_dir(path: str) -> int:
    return os.open(path, os.O_RDONLY | os.O_CLOEXEC)


def _fsync_each(
    paths: list[str], cursor: Cursor | None, keep: Callable[[Fault], object]
) -> dict[str, Fault]:
    """Open each parent directory through `retry_listed`, as the real
    `sync_filesystems` stats it. Return missing directories and fsync each existing
    file under the other directories. Keep no `syncfs` fault. The real one opens
    the files only after a `syncfs` fails."""
    absent: dict[str, Fault] = {}
    for path in dict.fromkeys(os.path.dirname(p) for p in paths):
        try:
            os.close(retry_listed(_open_dir, path))
        except FileNotFoundError:
            absent[path] = Fault("stat", "ENOENT", path)
    for path in paths:
        if os.path.dirname(path) in absent:
            continue
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return absent


@pytest.fixture(autouse=True, scope="session")
def _fsync_for_syncfs() -> Iterator[None]:
    """`sync_filesystems` runs one `syncfs` per filesystem, which waits for every
    dirty page on it (syncfs(2)). The temp dir's filesystem holds the pages of every
    other process that writes there, so a test's time would be theirs: on a busy host
    one call took minutes. An fsync of each file gives those files the same
    writeback, which the cold cache tests need before their fadvise drops them. The
    runner's `baseline_sync` would wait the same way and writes back no file of the
    run, so it syncs nothing."""
    with pytest.MonkeyPatch.context() as patch:
        for module in SYNCING_MODULES:
            patch.setattr(module, "sync_filesystems", _fsync_each)
        patch.setattr(prism_bench.runner, "baseline_sync", lambda path: (None, None))
        yield


@pytest.fixture
def real_syncfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the real `sync_filesystems` and `baseline_sync`, for a test of their
    `syncfs` calls."""
    for module in SYNCING_MODULES:
        monkeypatch.setattr(module, "sync_filesystems", REAL_SYNC_FILESYSTEMS)
    monkeypatch.setattr(prism_bench.runner, "baseline_sync", REAL_BASELINE_SYNC)


@pytest.fixture(autouse=True, scope="session")
def _umask_022() -> Iterator[None]:
    """`prism remote deploy` and `submit` refuse a workdir that group or others can
    write, and the remote tests make their workdirs with `mkdir`, so the session runs
    under CI's umask, 022, and not the caller's, such as the 002 of a login with a
    private user group."""
    umask = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(umask)


@pytest.fixture(autouse=True)
def _release_ports() -> Iterator[None]:
    """Hold each port that the test took from `support.ranks.free_port` until the
    test ends, then close its claim."""
    yield
    ranks.release_ports()


@pytest.fixture(autouse=True)
def _integration_marker(request: pytest.FixtureRequest) -> Iterator[None]:
    """Set `support.ranks.integration` while the test runs, so
    `run_process_ranks` refuses a test without the `integration` marker, which a
    test that runs rank processes carries (REVIEW.md T5)."""
    ranks.integration = request.node.get_closest_marker("integration") is not None
    yield
    ranks.integration = False


@pytest.fixture(autouse=True)
def _fresh_scenario_classes() -> Iterator[None]:
    """Clear the cache of `load_scenario` before and after the test, so the test
    loads the class that `REGISTRY` names while it runs."""
    load_scenario.cache_clear()
    yield
    load_scenario.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_fd_limit_start() -> Iterator[None]:
    """Set the soft `RLIMIT_NOFILE` that `raise_fd_limit` raises from to the one
    the test process started with, before and after each test, so no test's raise
    adds to another's and no faked limit outlives its test."""
    comm_module._fd_start_soft = _STARTING_SOFT_NOFILE
    yield
    comm_module._fd_start_soft = _STARTING_SOFT_NOFILE


@pytest.fixture
def empty_path(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point `PATH` at an empty directory, so `prism env` finds no tool to hash or
    start and no `nvidia-smi` to ask, which takes seconds on a slow runner."""
    monkeypatch.setenv("PATH", str(tmp_path_factory.mktemp("empty-path")))


@pytest.fixture
def think_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Yield an empty directory that `think_profiles` reads in place of the
    packaged one, and clear its cache before and after the test."""
    from prism_bench.scenarios.think import think_profiles

    directory = tmp_path / "think"
    directory.mkdir()
    monkeypatch.setattr("prism_bench.scenarios.think.THINK_PROFILE_DIR", directory)
    think_profiles.cache_clear()
    yield directory
    think_profiles.cache_clear()


@pytest.fixture
def tree_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Yield an empty directory that `tree_profiles` reads in place of the
    packaged one, and clear its cache before and after the test."""
    from prism_bench.scenarios.reposhape import tree_profiles

    directory = tmp_path / "tree"
    directory.mkdir()
    monkeypatch.setattr("prism_bench.scenarios.reposhape.TREE_PROFILE_DIR", directory)
    tree_profiles.cache_clear()
    yield directory
    tree_profiles.cache_clear()


@pytest.fixture
def forked(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Return the pids of the workers that `Workers.start` forks in this test, also
    when the start fails, so the test can check that it reaped them while a child
    of an earlier test of the same process, such as the node that
    `support.fake_dom` keeps, still lives. A rank process of `run_process_ranks`
    holds its own copy of the list, with the pids of the workers it forked."""
    from prism_bench.scenarios.workers import Workers

    pids: list[int] = []
    start = Workers.start

    def record(self: Workers, *args: Any, **kwargs: Any) -> None:
        try:
            start(self, *args, **kwargs)
        finally:
            pids.extend(self.pids)

    monkeypatch.setattr(Workers, "start", record)
    return pids


@pytest.fixture
def git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run git with no global or system config, no caller variable that names a
    repository, and a fixed identity."""
    for name in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "A U Thor")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "author@example.com")


def beds_down(beds: Path) -> None:
    """Take the beds under `beds` down, and fail with the exit code and stderr of
    `testbeds.sh down` when it does not exit 0."""
    down = subprocess.run(
        ["sudo", "-n", str(TESTBEDS), "down", str(beds)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert down.returncode == 0, (
        f"testbeds.sh down {beds} exited {down.returncode}: {down.stderr}"
    )


@pytest.fixture
def beds(tmp_path: Path) -> Iterator[dict[str, Path]]:
    sudo = subprocess.run(["sudo", "-n", "true"], check=False, capture_output=True)
    if sudo.returncode != 0:
        needs = "needs passwordless sudo for loop mounts"
        if os.environ.get("PRISM_TEST_REQUIRE_BEDS"):
            pytest.fail(f"{needs}, and PRISM_TEST_REQUIRE_BEDS is set")
        pytest.skip(needs)
    beds = tmp_path / "beds"
    try:
        up = subprocess.run(
            ["sudo", "-n", str(TESTBEDS), "up", str(beds), "--size", "512M"],
            check=True,
            capture_output=True,
            text=True,
        )
        yield {fs: Path(path) for fs, path in json.loads(up.stdout).items()}
    finally:
        beds_down(beds)


@pytest.fixture
def ext4(beds: dict[str, Path]) -> Path:
    return beds["ext4"]
