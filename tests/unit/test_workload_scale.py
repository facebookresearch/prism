# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Each scenario's declared `param_scale` matches the op, byte, and scanned entry
counts of real runs at two world sizes, phase by phase, for the params of each case,
each `phase_op_unit` key names a phase those runs hold, a record and `prism describe`
name in `phase_op_unit` only phases that their params run, a record names them
without reading them again, and params can name the op of a phase."""

import contextlib
import functools
import io
import json
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from check_scenario import CONTRACT_PATH, split_case
from support.fakes import TickingClock
from support.planted import requirement_marks, run_ranks
from support.profiles import small_tree_doc
from support.ranks import run_process_ranks, run_thread_ranks

from prism_bench import runner
from prism_bench.cli import describe
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.agent import AgentSession, AgentSessionParams
from prism_bench.scenarios.base import Requirement, workload_for

CONTRACT = json.loads(CONTRACT_PATH.read_text())


class Case(NamedTuple):
    """The params of one checked run, the two world sizes it runs at, the params
    it sets whose doubling moves no count of this run, as `UNSEEN` names them for
    every run of a scenario, and whether its ranks fork workers, so that it runs
    on process ranks and carries the `integration` marker."""

    name: str
    params: dict[str, Any]
    worlds: tuple[int, int]
    unseen: frozenset[str] = frozenset()
    forks: bool = False


DATA = {
    "file_size": [8192],
    "block_size": 4096,
    "files_per_rank": 2,
    "pool_bytes": 8192,
    "durability": "close",
    "duration_s": None,
}
READ = {**DATA, "cache": "as-is"}
TREE = {"num_files": 4, "total_bytes": 4096, "events": 2}
CHECKOUT = {
    "num_files": 4,
    "total_bytes": 4096,
    "experiments_per_rank": 1,
    "files_per_commit": 2,
    "file_size": 64,
    "placement": "same_node",
}
# Each record is 1 KiB, so a writer seals at record 16 and at its last.
EVENTLOG = {
    "duration_s": None,
    "records_per_writer": 20,
    "records_per_s": 0,
    "record_sigma": 0,
    "segment_bytes": "16KiB",
    "flush": "fdatasync",
    "flush_every": 2,
    "placement": "same_node",
    "poll_interval_ms": 0,
}
CASES = [
    Case("data.read", READ, (1, 2)),
    Case("data.read", {**READ, "assign": "peer"}, (1, 2)),
    Case("data.read", {**READ, "assign": "all"}, (1, 2)),
    Case("data.read", {**READ, "list": True}, (1, 2)),
    Case(
        "data.read",
        {**READ, "read_fraction": 0.5, "access": "random", "range_bytes": 4096},
        (1, 2),
    ),
    Case("data.write", DATA, (1, 2)),
    Case(
        "swarm.board",
        {"post_size": 64, "posts_per_flush": 1, "flushes": 3, "placement": "same_node"},
        (2, 3),
    ),
    Case(
        "swarm.board",
        {
            "post_size": 64,
            "posts_per_flush": 1,
            "flushes": 3,
            "placement": "same_node",
            "publish": "append",
            "writer_fd": "held",
        },
        (2, 3),
    ),
    Case(
        "swarm.board",
        {
            "post_size": 64,
            "posts_per_flush": 1,
            "flushes": 3,
            "placement": "same_node",
            "publish": "copyfile",
            "change": "shrink",
            "check": "digest",
        },
        (2, 3),
    ),
    Case(
        "swarm.publish",
        {
            "num_files": 4,
            "total_bytes": 4096,
            "attempts": 2,
            "browses": 2,
            "missing_lookups": 1,
            "placement": "same_node",
            "cache": "as-is",
        },
        (2, 3),
    ),
    Case(
        "swarm.publish",
        {
            "num_files": 4,
            "total_bytes": 4096,
            "attempts": 2,
            "browses": 2,
            "missing_lookups": 1,
            "placement": "same_node",
            "cache": "as-is",
            "layout": "wide",
            "history_attempts": 2,
            "key_dirs": 2,
        },
        (2, 3),
    ),
    Case("swarm.checkout", {**CHECKOUT, "readers": 0}, (1, 2)),
    Case("swarm.checkout", CHECKOUT, (2, 3)),
    # No case sets writers_per_rank: a forked writer reads its own copy of the
    # rank's TickingClock, which lags the rank's, so its spans start before the
    # window. tests/integration/test_eventlog_multirank.py counts their ops.
    Case("swarm.eventlog", {**EVENTLOG, "consumers": 0}, (1, 2)),
    Case("swarm.eventlog", EVENTLOG, (2, 3)),
    Case("swarm.eventlog", {**EVENTLOG, "consume": "tail"}, (2, 3)),
    Case("swarm.eventlog", {**EVENTLOG, "consumers": 0, "compact": 2}, (1, 2)),
    Case("metadata.create", {"files_per_rank": 5, "file_size": 4096}, (1, 2)),
    Case("metadata.delete", {"files_per_rank": 5}, (1, 2)),
    Case("metadata.list", {"files_per_rank": 5, "listings": 3}, (1, 2)),
    # Scans due at 0, 100, and 200 ms, or every 50 ms at twice the rate, leave 50 ms
    # before the stonewall for a late start.
    Case(
        "metadata.list",
        {"scan_rate": 10, "duration_s": 0.3, "entries_per_dir": 3, "dirs": 8},
        (1, 2),
    ),
    Case("metadata.mkdir", {"files_per_rank": 5}, (1, 2)),
    Case("metadata.mkdir_tree", {"fanout": 2, "tree_depth": 2}, (1, 2)),
    Case("metadata.rename", {"files_per_rank": 5}, (1, 2)),
    Case("metadata.stat", {"files_per_rank": 5}, (1, 2)),
    Case("metadata.stat", {"files_per_rank": 5, "names": "missing"}, (1, 2)),
    Case("metadata.stat", {"files_per_rank": 5, "revisit_s": [0.01]}, (1, 2)),
    Case(
        "metadata.stat", {"files_per_rank": 5, "layout": "shared", "hot": True}, (1, 2)
    ),
    Case(
        "selftest.sleep",
        {"ops": 3, "warmup_ops": 1, "bytes_per_op": 10, "sleep_ns": 1000},
        (1, 2),
    ),
    Case("coord.append", {"records_per_rank": 3, "record_size": 64}, (1, 2)),
    Case(
        "coord.pingpong",
        {"rounds": 3, "payload_size": 64, "pairing": "same_node"},
        (2, 4),
    ),
    Case("coord.visibility", {"rounds": 3, "pairing": "same_node"}, (2, 4)),
    Case(
        "coord.visibility",
        {"rounds": 3, "pairing": "same_node", "pollers_per_rank": 2},
        (2, 4),
        forks=True,
    ),
    Case(
        "swarm.state",
        {"ops_per_rank": 3, "value_size": 64, "placement": "same_node"},
        (1, 2),
    ),
    Case(
        "swarm.state",
        {
            "ops_per_rank": 3,
            "value_size": 64,
            "placement": "same_node",
            "keys": 4,
            "key_dirs": 2,
        },
        (1, 2),
    ),
    Case("swarm.sqlite", {"txns_per_rank": 3, "row_size": 64}, (1, 2)),
    Case("swarm.sqlite", {"share": "host", "txns_per_rank": 3, "row_size": 64}, (1, 2)),
    Case("workflow.tar", TREE, (1, 2)),
    Case("workflow.untar", TREE, (1, 2)),
    Case("workflow.copy_tree", TREE, (1, 2)),
    Case("workflow.git_clone", TREE, (1, 2)),
    # total_bytes moves the bytes of a clone but no count of a status, which moves
    # no bytes, so this case names it and UNSEEN does not.
    Case(
        "workflow.git_clone",
        {**TREE, "mode": "status"},
        (1, 2),
        unseen=frozenset({"total_bytes"}),
    ),
    Case("workflow.python_import", {"events": 2}, (1, 2)),
    # No case sets agents_per_rank, for the reason no case sets writers_per_rank.
    Case(
        "agent.tools",
        {
            "tree_profile": "small",
            "think_scale": 0,
            "duration_s": None,
            "iterations": 1,
        },
        (1, 2),
    ),
    # Every herd phase and the cleanup run here.
    Case(
        "agent.tools",
        {
            "tree_profile": "small",
            "think_scale": 0,
            "duration_s": None,
            "iterations": 0,
            "herd_classes": [
                "view",
                "search",
                "find",
                "list",
                "run",
                "test",
                "git",
                "edit",
            ],
            "herd_ops": 1,
            "spawn_control": True,
            "cleanup": True,
        },
        (1, 2),
    ),
]
UNCHECKED = {
    "agent.session": "each agent draws its steps from a seed of its global index",
    "checkpoint.dcp_load": "needs torch",
    "checkpoint.dcp_load_full": "needs torch",
    "checkpoint.dcp_save": "needs torch",
    "checkpoint.torch_load": "needs torch",
    "checkpoint.torch_save": "needs torch",
    "coord.claim": "ranks race for tasks, so a rank's share of the claims varies",
    "coord.lock": "fcntl(2) locks belong to a process, so thread ranks share them",
    "coord.replace": "a reader's op count is the reads it makes while writers replace",
    "fio.job": "declares no work param, and needs fio",
    "workflow.conda": "needs conda",
}
# Phases whose op count is the tries a reader makes until it sees the final data,
# which timing sets.
POLLED = {("swarm.board", "race"), ("swarm.eventlog", "poll")}
# Work params that size only entries inside one op, which no record counts.
UNSEEN = {
    ("metadata.list", "files_per_rank"),
    ("swarm.checkout", "num_files"),
    ("swarm.checkout", "total_bytes"),
    ("swarm.publish", "missing_lookups"),
    ("swarm.sqlite", "row_size"),
    ("workflow.copy_tree", "num_files"),
    ("workflow.git_clone", "num_files"),
    ("workflow.untar", "num_files"),
}


@pytest.fixture(autouse=True)
def small_tree(tree_dir: Path) -> None:
    """Install the test tree `small@1` that the agent.tools case runs, since a
    packaged tree takes seconds to build and clone."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))


class Work(NamedTuple):
    """One phase's name, its ranks with ops, the ops and bytes they moved together,
    and the entries their paced scans listed, 0 without scans."""

    phase: str
    ranks: int
    ops: int
    bytes: int
    entries: int


@functools.cache
def _work(name: str, params_json: str, world: int, forks: bool) -> tuple[Work, ...]:
    """Run `name` at `world` thread ranks, or process ranks when its ranks `forks`
    workers, each on its own `TickingClock`, which only its readings and sleeps
    move, and return each phase's `Work`. So no host stall moves a count, such as
    the sleeps that selftest.sleep's verify holds to their asked length, or the
    scans that metadata.list paces to `scan_rate`."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.MonkeyPatch.context() as mp,
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        # swarm.publish builds its trees under the temp dir.
        mp.setattr(tempfile, "tempdir", tmp)
        root = Path(tmp) / "root"
        root.mkdir()
        codes, record = run_ranks(
            name,
            root,
            json.loads(params_json),
            world,
            mp,
            own_clock=TickingClock,
            ranks=run_process_ranks if forks else run_thread_ranks,
        )
    assert codes == [0] * world, record["error"]
    work = []
    for phase in record["phases"]:
        rows = [r for r in phase["per_rank"] if r["ops"]]
        ops, moved = sum(r["ops"] for r in rows), sum(r["bytes"] for r in rows)
        entries = (phase.get("scans") or {}).get("entries", 0)
        work.append(Work(phase["name"], len(rows), ops, moved, entries))
    return tuple(work)


def _doubled(value: Any) -> Any:
    return [2 * v for v in value] if isinstance(value, list) else 2 * value


def _holds(small: Work, large: Work, field: str) -> set[str]:
    """Return the scales that one count, ops, bytes, or entries, of one phase fits
    from the smaller world to the larger: `total` when the job's count is the same,
    and `per_rank` when each rank with ops has the same share."""
    a, b = getattr(small, field), getattr(large, field)
    holds = {"total"} if a == b else set()
    if a * large.ranks == b * small.ranks:
        holds.add("per_rank")
    return holds


REAL_CHILDREN = {"agent.tools", "swarm.checkout", "workflow.git_clone"}
"""The scenarios whose runs start real child processes: the tools of the
`agent.tools` hub and herd, a second each run, the 13 to 20 git processes of
each `swarm.checkout` run, and the git processes that commit the tree and clone
it in each `workflow.git_clone` run, which bring a case's three runs over a
second."""


def _marks(name: str, forks: bool) -> list[pytest.MarkDecorator]:
    return [pytest.mark.integration] if name in REAL_CHILDREN or forks else []


@pytest.mark.parametrize(
    ("case", "param"),
    [
        pytest.param(
            c,
            p,
            id=f"{c.name}-{i}-{p}",
            marks=[*_marks(c.name, c.forks), pytest.mark.integration]
            if (c.name, p)
            in {
                ("swarm.board", "flushes"),
                ("swarm.board", "post_size"),
                ("swarm.publish", "attempts"),
                ("swarm.eventlog", "records_per_writer"),
                ("metadata.stat", "files_per_rank"),
                ("coord.pingpong", "rounds"),
                ("swarm.state", "ops_per_rank"),
                ("swarm.sqlite", "txns_per_rank"),
                ("swarm.sqlite", "row_size"),
                ("workflow.python_import", "events"),
            }
            else _marks(c.name, c.forks),
        )
        for i, c in enumerate(CASES)
        for p in load_scenario(c.name).workload.param_scale
        if p in c.params and _doubled(c.params[p]) != c.params[p]
    ],
)
def test_declared_scale_matches_counts(case: Case, param: str) -> None:
    """Each phase count that doubling `param` changes, ops, bytes, or entries, fits
    the declared scale from the smaller world to the larger. A null scale needs one
    such count that fits neither. A param at 0 doubles to itself, so it has no
    case. The cases of `REAL_CHILDREN` and the cases that fork carry the
    `integration` marker. Each case runs jobs of its scenario at two world sizes,
    which a cache shares between the cases of one row, and one with its param
    doubled. The cases of the scenario and param pairs that its integration mark
    names run with the integration tests, since each pair had a case that took 1.5 s
    or more in each of two local 2-CPU runs."""
    cls = load_scenario(case.name)
    typed = cls.Params.model_validate(case.params)
    declared = workload_for(cls(), typed, cls().phases(typed)).param_scale
    doubled = {**case.params, param: _doubled(case.params[param])}
    small, large = (
        _work(case.name, json.dumps(case.params), w, case.forks) for w in case.worlds
    )
    more = _work(case.name, json.dumps(doubled), case.worlds[0], case.forks)
    fits = [
        _holds(s, l, field)
        for s, l, m in zip(small, large, more, strict=True)
        if (case.name, s.phase) not in POLLED
        for field in ("ops", "bytes", "entries")
        if getattr(m, field) != getattr(s, field)
    ]
    if (case.name, param) in UNSEEN or param in case.unseen:
        assert fits == [], f"{param} sizes a count, so drop it from UNSEEN or unseen"
    elif declared[param] is None:
        assert set() in fits, f"{param} fits a scale in every phase: {fits}"
    else:
        assert fits, f"no phase count of {case.name} moves with {param}"
        assert all(declared[param] in f for f in fits), f"{param} fits {fits}"


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=_marks(n, any(c.forks for c in CASES if c.name == n)))
        for n in sorted({c.name for c in CASES})
    ],
)
def test_phase_op_unit_names_a_phase_that_runs(name: str) -> None:
    """Each phase that `phase_op_unit` names runs in some case. The scenarios of
    `REAL_CHILDREN` and those with a case that forks carry the `integration`
    marker."""
    ran = {
        w.phase
        for c in CASES
        if c.name == name
        for w in _work(name, json.dumps(c.params), c.worlds[0], c.forks)
    }
    named = set(load_scenario(name).workload.phase_op_unit)
    assert named <= ran, f"no run of {name} holds phases {named - ran}"


@pytest.mark.parametrize(
    ("name", "params", "workload"),
    [
        pytest.param(
            "data.read",
            {**READ, "assign": "all", "list": True},
            {
                "op_unit": "one whole-file read",
                "phase_op_unit": {
                    "list": "one stat of an entry of the dataset root's walk"
                },
                "synchronized": False,
                "param_scale": {"file_size": None, "files_per_rank": None},
            },
            id="data.read",
        ),
        pytest.param(
            "data.read",
            READ,
            {
                "op_unit": "one whole-file read",
                "phase_op_unit": {},
                "synchronized": False,
                "param_scale": {"file_size": "per_rank", "files_per_rank": "per_rank"},
            },
            id="data.read-no-list",
        ),
        pytest.param(
            "workflow.git_clone",
            TREE,
            {
                "op_unit": "one checkout of the whole tree",
                "phase_op_unit": {},
                "synchronized": False,
                "param_scale": {
                    "events": "per_rank",
                    "num_files": "per_rank",
                    "total_bytes": "per_rank",
                },
            },
            id="workflow.git_clone-clone",
        ),
        pytest.param(
            "metadata.list",
            {"scan_rate": 100, "duration_s": 0.02, "entries_per_dir": 3, "dirs": 2},
            {
                "op_unit": (
                    "one directory scan, a full listing of one directory, which "
                    "the client directory cache can serve"
                ),
                "phase_op_unit": {},
                "synchronized": False,
                "param_scale": {
                    "files_per_rank": None,
                    "listings": None,
                    "tree_depth": None,
                    "fanout": None,
                    "entries_per_dir": "total",
                    "scan_rate": "total",
                },
            },
            id="metadata.list-paced",
        ),
    ],
)
def test_record_holds_the_workload_for_its_params(
    name: str,
    params: dict[str, Any],
    workload: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codes, record = run_ranks(name, tmp_path, params, 1, monkeypatch)
    assert (codes, record["workload"]) == ([0], workload)


AGENT_SCALE = {
    "agents_per_rank": "per_rank",
    "iterations": "per_rank",
    "search_files": "per_rank",
    "edit_files": "per_rank",
    "peer_reads": "per_rank",
    "note_size": "per_rank",
    "probe_ops": "per_rank",
    "episodes": "per_rank",
    "memory_files": "per_rank",
}
LIST_SCALE = {
    "listings": "per_rank",
    "tree_depth": "per_rank",
    "fanout": "per_rank",
    "entries_per_dir": "total",
    "scan_rate": "total",
}


@pytest.mark.parametrize(
    ("name", "params", "scale"),
    [
        pytest.param(
            "metadata.list",
            {"layout": "shared", "files_per_rank": 5, "listings": 3},
            {"files_per_rank": None, **LIST_SCALE},
            id="list-shared",
        ),
        pytest.param(
            "metadata.list",
            {"layout": "per_rank", "files_per_rank": 5, "listings": 3},
            {"files_per_rank": "per_rank", **LIST_SCALE},
            id="list-per_rank",
        ),
        pytest.param(
            "workflow.git_clone",
            {"mode": "status"},
            {"events": "per_rank", "num_files": "per_rank", "total_bytes": None},
            id="git-status",
        ),
        pytest.param(
            "coord.replace",
            {},
            {
                "files": "total",
                "file_size": "per_rank",
                "tree_files": None,
                "replaces": None,
            },
            id="replace",
        ),
        *(
            pytest.param(
                "agent.session",
                {"share": share},
                {**AGENT_SCALE, "num_files": tree, "total_bytes": tree},
                id=f"agent-{share}",
            )
            for share, tree in [("dir", "per_rank"), ("tree", None), ("file", None)]
        ),
        pytest.param(
            "swarm.eventlog",
            {"consumers": 0},
            {"records_per_writer": "per_rank", "writers_per_rank": "per_rank"},
            id="eventlog-writers-only",
        ),
        pytest.param(
            "swarm.eventlog",
            {"consumers": 1},
            {"records_per_writer": None, "writers_per_rank": None},
            id="eventlog-consumers",
        ),
    ],
)
def test_param_scale_follows_the_params(
    name: str, params: dict[str, Any], scale: dict[str, Any]
) -> None:
    cls = load_scenario(name)
    typed = cls.Params.model_validate(params)
    assert workload_for(cls(), typed, cls().phases(typed)).param_scale == scale


# The phases whose own op `prism describe` names, which the defaults run. The other
# declared phase ops, such as `cleanup` of `agent.session`, `list` of `data.read`,
# and `status` of `workflow.git_clone`, belong to phases the defaults skip.
DEFAULT_PHASE_OPS = {
    "agent.session": ["startup"],
    "agent.tools": ["startup", "steady"],
    "swarm.board": ["race-publish", "visibility"],
    "swarm.checkout": ["fork"],
    "swarm.eventlog": ["poll", "query", "seal"],
}


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_describe_names_the_op_of_default_phases_only(name: str) -> None:
    named = describe(name)["workload"]["phase_op_unit"]
    assert sorted(named) == DEFAULT_PHASE_OPS.get(name, [])


@pytest.mark.parametrize(
    ("name", "params"),
    [
        pytest.param(
            name,
            case,
            id=f"{name}-{i}",
            marks=[*requirement_marks(name), pytest.mark.integration]
            if name in ("swarm.checkout", "workflow.git_clone")
            else requirement_marks(name),
        )
        for name, cases in sorted(CONTRACT["checked"].items())
        for i, case in enumerate(cases)
    ],
)
def test_record_names_only_its_phases(
    name: str, params: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exempt scenarios, such as `agent.session` with its optional `cleanup`, are
    pinned by `prism describe` at the defaults and by
    `test_workload_for_merges_phase_op_units`. Its swarm.checkout and
    workflow.git_clone cases run with the integration tests, since its
    `swarm.checkout-0` and `workflow.git_clone-2` cases run their scenario, start git
    children, and took 1.5 s or more in each of two local 2-CPU runs."""
    case, ranks = split_case(params)
    # A cold cache waits in real time for the kernel to drop pages, and no phase
    # name depends on the cache.
    if "cache" in load_scenario(name).Params.model_fields:
        case.setdefault("cache", "as-is")
    codes, record = run_ranks(
        name, tmp_path, case, ranks, monkeypatch, own_clock=TickingClock
    )
    assert codes == [0] * ranks, record["error"]
    ran = {p["name"] for p in record["phases"]}
    assert set(record["workload"]["phase_op_unit"]) <= ran


def test_record_outlives_a_vanished_job_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record names the phases read before the run, so a `fio.job` whose job
    file is gone when the run fails still writes its record."""
    job = tmp_path / "j.fio"
    job.write_text("[w]\nrw=write\n")

    def requirement_met(name: Requirement, target: str | None) -> bool:
        job.unlink()
        return False

    monkeypatch.setattr(runner, "requirement_met", requirement_met)
    codes, record = run_ranks("fio.job", tmp_path, {"job": str(job)}, 1, monkeypatch)
    assert (codes, record["status"], record["error"]["kind"]) == (
        [3],
        "skipped",
        "missing_dependency",
    )


def test_workload_for_merges_phase_op_units() -> None:
    class Params(AgentSessionParams):
        def phase_op_units(self) -> dict[str, str]:
            return {"startup": "one x", "steady": "one y"}

    params = Params(cleanup=True)
    workload = workload_for(AgentSession(), params, AgentSession().phases(params))
    assert workload.phase_op_unit == {
        "startup": "one x",
        "cleanup": "one agent's workspace removal",
        "steady": "one y",
    }


def test_every_scenario_is_checked_or_says_why() -> None:
    assert sorted({c.name for c in CASES} | set(UNCHECKED)) == sorted(REGISTRY)
    assert not {c.name for c in CASES} & set(UNCHECKED)
