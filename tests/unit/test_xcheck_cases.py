# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""tools/xcheck/cases.py: each case's statistics read from literal records, side
files, and stand-in tools or work script processes, the files its `prepare` lays
out, and the form of every case."""

import json
import re
import shlex
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from support.profiles import small_tree_doc
from xcheck import cases, kit, tooling
from xcheck.cases import (
    CASES,
    FLOOR_NS,
    Ctx,
    PrismRun,
    RatioCase,
)

from prism_bench.crosscheck import Count, XcheckDocument
from prism_bench.record import (
    AppendOutcome,
    Leftovers,
    PhaseHazards,
    RunRecord,
    SemanticsCheck,
    StaleRead,
)
from prism_bench.scenarios import REGISTRY, home, load_scenario
from prism_bench.scenarios.reposhape import repo_shape
from prism_bench.storage.posix import MountEntry
from prism_bench.summary import build_summary, xcheck_rows_for
from prism_bench.toolchain import child_env

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "tools/xcheck"
GOLDEN = RunRecord.model_validate_json(
    (ROOT / "tests/golden/record_v1_ok.json").read_text()
)
K4, K5, K6, K7 = (
    "swarm.sqlite/private-wal",
    "swarm.sqlite/shared-cross-node",
    "coord.append/cross-node",
    "coord.lock/flock",
)
TAIL = "swarm.board/held-writer-tail"
FORUMS = {
    "swarm.board/forum-same-size": "same_size",
    "swarm.board/forum-shrink": "shrink",
}
HISTORY, KEY_DIRS, REAP, BLOB = (
    "swarm.publish/history",
    "swarm.publish/key_dirs",
    "swarm.publish/reap-holder",
    "swarm.publish/blob-refresh",
)
APPEND, BUFFERED, SYNC_EVERY, SEAL = (
    "swarm.eventlog/append",
    "swarm.eventlog/append-buffered",
    "swarm.eventlog/append-sync-every",
    "swarm.eventlog/seal",
)
STAT_EVENTS = {
    "coord.visibility/events-create-stat": "create",
    "coord.visibility/events-touch-stat": "touch",
    "coord.visibility/events-delete-stat": "delete",
}
NESTED = "coord.visibility/events-nested-dirmtime"
HOST, SESSIONS = "swarm.sqlite/host-readers", "swarm.sqlite/sessions"
PARTS = [f"agent.tools/harness-{p}" for p in ("transcript", "hooks", "db", "state")]


def ratio_case(case_id: str) -> RatioCase:
    case = CASES[case_id]
    assert isinstance(case, RatioCase)
    return case


def ctx_for(tmp_path: Path, tool: Path) -> Ctx:
    run_dir, out = tmp_path / "run", tmp_path / "out"
    run_dir.mkdir()
    out.mkdir()
    return Ctx(tmp_path, out, run_dir, str(tool), (), 0)


def stand_in(path: Path, body: str) -> Path:
    """Write a sh script that saves its arguments one per line in `<path>.args` and
    then runs `body`."""
    path.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"\n{body}\n')
    path.chmod(0o755)
    return path


def with_phase(name: str, p50_ns: int | None) -> RunRecord:
    """The golden record, whose phases are named `sleep`, with a last phase `name`
    whose median latency is `p50_ns`."""
    last = GOLDEN.phases[0]
    latency = last.latency.model_copy(update={"p50_ns": p50_ns})
    phase = last.model_copy(update={"name": name, "latency": latency})
    return GOLDEN.model_copy(update={"phases": [*GOLDEN.phases, phase]})


def steady(ns: int) -> dict[str, Any]:
    return {"step_part_ns": {"lstat_pass": {"n": 10, "ops": 10000, "ns": ns}}}


def test_k1_prism_stat() -> None:
    record = GOLDEN.model_copy(
        update={"ranks": GOLDEN.ranks.model_copy(update={"world_size": 2})}
    )
    raws = {"r0-steady": steady(25_000_000), "r1-steady": steady(35_000_000)}
    stat = ratio_case("agent.session/steady-lstat").prism_stat
    assert stat(PrismRun(record, raws)) == 3000.0
    with pytest.raises(KeyError, match="r1-steady"):
        stat(PrismRun(record, {"r0-steady": steady(25_000_000)}))


@pytest.mark.parametrize(
    ("case_id", "phase"),
    [
        ("agent.session/probe-stat-herd", "op-stat"),
        ("agent.session/probe-grep", "op-grep"),
        (HISTORY, "browse"),
        (KEY_DIRS, "browse"),
        (BLOB, "evaluate"),
    ],
)
def test_probe_prism_stat(case_id: str, phase: str) -> None:
    stat = ratio_case(case_id).prism_stat
    assert stat(PrismRun(with_phase(phase, 41250), {})) == 41250.0
    assert stat(PrismRun(with_phase(phase, None), {})) == 0.0
    with pytest.raises(KeyError, match=phase):
        stat(PrismRun(GOLDEN, {}))


def fio_doc(n: int) -> str:
    clat = {"N": n, "mean": 1458.25, "percentile": {"50.000000": 1384}}
    idle = {"total_ios": 0, "clat_ns": {"N": 0, "mean": 0.0, "percentile": {}}}
    return json.dumps(
        {
            "jobs": [
                {"read": {"total_ios": n, "clat_ns": clat}, "write": idle, "trim": idle}
            ]
        }
    )


def test_k1_tool_stat(tmp_path: Path) -> None:
    fio = stand_in(tmp_path / "fio", f"echo '{fio_doc(71390)}'")
    ctx = ctx_for(tmp_path, fio)
    assert ratio_case("agent.session/steady-lstat").tool_stat(ctx, False) == 1458.25
    args = Path(f"{fio}.args").read_text().split()
    assert args == ["--output-format=json+", str(ctx.out / "steady-lstat.fio")]


def test_k2_tool_stat(tmp_path: Path) -> None:
    fio = stand_in(tmp_path / "fio", f"echo '{fio_doc(8000)}'")
    ctx = ctx_for(tmp_path, fio)
    stat = ratio_case("agent.session/probe-stat-herd").tool_stat
    assert stat(ctx, False) == 1384
    args = Path(f"{fio}.args").read_text().split()
    assert args == ["--output-format=json+", str(ctx.out / "probe-stat-herd.fio")]
    stand_in(fio, f"echo '{fio_doc(7999)}'")
    with pytest.raises(ValueError, match="^fio did 7999 stats, expected 8000$"):
        stat(ctx, False)


HYPERFINE = """\
out=$(sed -n '/--export-json/{n;p;}' "$0.args")
cat > "$out" <<'EOF'
{"schema_version": 2, "results": [
 {"measurements": [{"time_wall_clock": {"value": 0.020}},
  {"time_wall_clock": {"value": 0.026}}, {"time_wall_clock": {"value": 0.019}}]},
 {"measurements": [{"time_wall_clock": {"value": 0.0015}},
  {"time_wall_clock": {"value": 0.0019}}, {"time_wall_clock": {"value": 0.0014}}]}
]}
EOF"""


@pytest.mark.parametrize(("control", "end"), [(False, "+"), (True, "';'")])
def test_k3_tool_stat(tmp_path: Path, control: bool, end: str) -> None:
    hyperfine = stand_in(tmp_path / "hyperfine", HYPERFINE)
    ctx = ctx_for(tmp_path, hyperfine)
    stat = ratio_case("agent.session/probe-grep").tool_stat
    assert stat(ctx, control) == 18_500_000
    src = ctx.run_dir / "src"
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        "-N",
        "--runs",
        "3",
        "--warmup",
        "1",
        "--export-json",
        str(ctx.out / "probe-grep-hf.json"),
        f"find {src} -type f -exec cat -- '{{}}' {end}",
        f"find {src} -maxdepth 0 -exec cat -- /dev/null ';'",
    ]


@pytest.mark.parametrize(
    ("case_id", "dirs", "lines"),
    [
        (
            "agent.session/steady-lstat",
            ["d0"],
            ["stat_type=lstat", "numjobs=1", "time_based=1", "runtime=10"],
        ),
        (
            "agent.session/probe-stat-herd",
            [f"d{j}" for j in range(16)],
            ["stat_type=stat", "numjobs=16", "number_ios=500"],
        ),
    ],
)
def test_filestat_job(
    tmp_path: Path, case_id: str, dirs: list[str], lines: list[str]
) -> None:
    ctx = ctx_for(tmp_path, tmp_path / "fio")
    ratio_case(case_id).prepare(ctx)
    name = case_id.split("/")[1]
    assert (ctx.out / f"{name}.fio").read_text().splitlines() == [
        f"; written by tools/xcheck for case {case_id}",
        "[global]",
        "ioengine=filestat",
        lines[0],
        f"directory={ctx.run_dir}",
        "filename_format=d$jobnum/f$filenum",
        "nrfiles=1000",
        "filesize=4k",
        "openfiles=1",
        *lines[1:],
        "group_reporting=1",
        f"[{name}]",
    ]
    assert sorted(p.name for p in ctx.run_dir.iterdir()) == sorted(dirs)


def test_k3_prepare_builds_the_agent_tree(tmp_path: Path) -> None:
    ctx = ctx_for(tmp_path, tmp_path / "hyperfine")
    ratio_case("agent.session/probe-grep").prepare(ctx)
    files = sorted(p for p in (ctx.run_dir / "src").rglob("*") if p.is_file())
    assert len(files) == 1000
    assert {p.parent.name for p in files} == {"d0000"}
    assert sum(p.stat().st_size for p in files) == 67108864
    manifest = json.loads((ctx.run_dir / "src.manifest.json").read_text())
    first = manifest["files"][0]
    assert (first["path"], first["size"], first["blake2b"][:16]) == (
        "d0000/f00000000",
        33577,
        "90d282e9dae33d72",
    )


def test_every_case_is_well_formed() -> None:
    for case_id, case in CASES.items():
        assert case.id == case_id
        assert case_id.startswith(f"{case.scenario}/")
        assert case.scenario in REGISTRY
        load_scenario(case.scenario).Params.model_validate(case.params)
        assert case.reference in tooling.LICENSES
        if isinstance(case, RatioCase):
            assert case.floor_ns == FLOOR_NS
            band = Fraction(1, 5) if case_id in PARTS else Fraction(1, 10)
            assert case.tolerance == band


@pytest.mark.parametrize("case_id", list(CASES))
def test_min_ranks_meets_the_rank_rule(case_id: str) -> None:
    """Each case requires at least as many ranks as its scenario needs on its nodes,
    and its scenario accepts the count of a case that runs on exactly that many."""
    case = CASES[case_id]
    params = load_scenario(case.scenario).Params.model_validate(case.params)
    fewest = next(
        (
            n
            for n in range(case.nodes, 65, case.nodes)
            if params.world_error(n, (case.nodes, n // case.nodes)) is None
        ),
        None,
    )
    assert fewest is not None, f"{case_id} accepts no world up to 64 ranks"
    assert case.min_ranks >= fewest
    world = (case.nodes, case.min_ranks // case.nodes)
    assert not case.exact_ranks or params.world_error(case.min_ranks, world) is None


def test_cases_matched_at_their_ranks_only_run_on_exact_ranks() -> None:
    """A case whose PRISM work matches its tool's only at its ranks runs PRISM on
    exactly those ranks. These are each one-rank case, whose tool works as one
    rank's agents, writers, or databases do, and the two cases whose store holds
    the attempts of 2 publishers beside 1 evaluator. The cases whose tool starts a
    copy per rank, or whose timed ops do the same work on more ranks, run on at
    least their ranks."""
    at_least = {
        "coord.append/cross-node": 2,
        "coord.lock/flock": 2,
        "coord.visibility/events-create-stat": 2,
        "coord.visibility/events-delete-stat": 2,
        "coord.visibility/events-nested-dirmtime": 2,
        "coord.visibility/events-touch-stat": 2,
        "swarm.board/forum-same-size": 2,
        "swarm.board/forum-shrink": 2,
        "swarm.board/held-writer-fdatasync": 2,
        "swarm.board/held-writer-fsync": 2,
        "swarm.board/held-writer-none": 2,
        "swarm.board/held-writer-tail": 2,
        "swarm.publish/blob-refresh": 2,
        "swarm.publish/reap-holder": 2,
        "swarm.sqlite/shared-cross-node": 2,
    }
    exact = {c.id: c.min_ranks for c in CASES.values() if c.exact_ranks}
    assert {c.id: c.min_ranks for c in CASES.values() if not c.exact_ranks} == at_least
    assert {i: n for i, n in exact.items() if n > 1} == {
        "swarm.publish/history": 3,
        "swarm.publish/key_dirs": 3,
    }


def test_only_tools_that_share_their_work_start_a_copy_per_rank() -> None:
    """A case whose tool shares its work among copies, as the writers, readers,
    pollers, or contenders of one file or database, starts one tool copy per
    rank. Every other case runs its tool as one process, whatever its ranks."""
    assert {c.id for c in CASES.values() if c.tool_per_rank} == {
        "coord.append/cross-node",
        "coord.lock/flock",
        "coord.visibility/events-create-stat",
        "coord.visibility/events-delete-stat",
        "coord.visibility/events-nested-dirmtime",
        "coord.visibility/events-touch-stat",
        "swarm.board/forum-same-size",
        "swarm.board/forum-shrink",
        "swarm.board/held-writer-tail",
        "swarm.sqlite/shared-cross-node",
    }


@pytest.mark.parametrize("case_id", list(CASES))
def test_document_covers_the_cases_records(case_id: str) -> None:
    """The compare row of a case's document covers a record of the case on the
    fewest ranks and nodes the case runs on, which holds every param as the
    scenario's `Params` dumps it."""
    case = CASES[case_id]
    fixture = json.loads((ROOT / "tests/fixtures/xcheck/sqlite-xfs.json").read_text())
    world = {"world_size": case.min_ranks, "num_nodes": case.nodes}
    doc = XcheckDocument.model_validate(
        fixture
        | world
        | {"case": case.id, "scenario": case.scenario, "params": case.record_params()}
    )
    (row,) = build_summary([], xchecks={"x.json": doc}).xchecks
    parsed = load_scenario(case.scenario).Params.model_validate(case.params)
    record = parsed.model_dump(mode="json")
    found = xcheck_rows_for(
        case.scenario,
        doc.scenario_version,
        record,
        case.min_ranks,
        case.nodes,
        doc.fs_type,
        doc.source_digest,
        [row],
    )
    assert found == [row]


def phase_run(name: str, **update: object) -> PrismRun:
    """A run whose one phase is `name`, with the fields of `update`."""
    phase = GOLDEN.phases[0].model_copy(update={"name": name, **update})
    return PrismRun(GOLDEN.model_copy(update={"phases": [phase]}), {})


def test_k4_prism_stat() -> None:
    latency = GOLDEN.phases[0].latency.model_copy(update={"mean_ns": 1953000.5})
    assert CASES[K4].prism_stat(phase_run("txn", latency=latency)) == 1953000.5


@pytest.mark.parametrize("flush", ["none", "fdatasync", "fsync"])
def test_held_writer_prism_stat(flush: str) -> None:
    case = ratio_case(f"swarm.board/held-writer-{flush}")
    assert case.params == {
        "publish": "append",
        "writer_fd": "held",
        "flush": flush,
        "post_size": 4096,
        "posts_per_flush": 1,
        "flushes": 200,
        "duration_s": None,
        "placement": "same_node",
    }
    latency = GOLDEN.phases[0].latency.model_copy(update={"mean_ns": 1505300.0})
    assert case.prism_stat(phase_run("append", latency=latency)) == 1505300.0
    with pytest.raises(KeyError, match="append"):
        case.prism_stat(phase_run("race"))


def append_doc(syncs: int, sync_mean: float) -> str:
    write = {"total_ios": 200, "clat_ns": {"mean": 4800.0}}
    sync = {"total_ios": syncs, "lat_ns": {"mean": sync_mean}}
    return json.dumps({"jobs": [{"write": write, "sync": sync}]})


@pytest.mark.parametrize(
    ("flush", "control", "syncs", "sync_mean", "line", "stat"),
    [
        ("fdatasync", False, 200, 1480000.0, ["fdatasync=1"], 1484800.0),
        ("fsync", False, 200, 2000000.0, ["fsync=1"], 2004800.0),
        ("fdatasync", True, 50, 1480000.0, ["fdatasync=4"], 374800.0),
        ("fsync", True, 50, 2000000.0, ["fsync=4"], 504800.0),
        ("none", False, 0, 0.0, [], 4800.0),
    ],
)
def test_held_writer_tool_stat(
    tmp_path: Path,
    flush: str,
    control: bool,
    syncs: int,
    sync_mean: float,
    line: list[str],
    stat: float,
) -> None:
    fio = stand_in(tmp_path / "fio", f"echo '{append_doc(syncs, sync_mean)}'")
    ctx = ctx_for(tmp_path, fio)
    case = ratio_case(f"swarm.board/held-writer-{flush}")
    assert case.tool_stat(ctx, control) == stat
    job = ctx.out / f"held-writer-{flush}.fio"
    assert Path(f"{fio}.args").read_text().split() == [
        "--output-format=json+",
        str(job),
    ]
    assert job.read_text().splitlines() == [
        f"; written by tools/xcheck for case swarm.board/held-writer-{flush}",
        "[global]",
        "ioengine=psync",
        "rw=write",
        "file_append=1",
        "fallocate=none",
        "bs=4096",
        "size=819200",
        *line,
        f"filename={ctx.run_dir}/append",
        "unlink=1",
        f"[held-writer-{flush}]",
    ]


def check(prop: str, violations: int, checked: int) -> SemanticsCheck:
    return SemanticsCheck.model_validate(
        {
            "property": prop,
            "promised": False,
            "checked": checked,
            "violations": violations,
            "example": None,
        }
    )


@pytest.mark.parametrize(
    ("case_id", "count"),
    [
        (K5, Count(3, 4000)),
        (K7, Count(5, 8000)),
        (TAIL, Count(2, 200)),
        (NESTED, Count(2, 200)),
        *((case_id, Count(9, 48113)) for case_id in FORUMS),
    ],
)
def test_check_prism_stat(case_id: str, count: Count) -> None:
    checks = [
        check("fcntl_exclusion", 3, 4000),
        check("flock_exclusion", 5, 8000),
        check("write_visible", 7, 401),
        check("visible_within_timeout", 2, 200),
        check("inplace_atomic", 9, 48113),
    ]
    run = PrismRun(GOLDEN.model_copy(update={"semantics": checks}), {})
    assert CASES[case_id].prism_stat(run) == count
    with pytest.raises(KeyError):
        CASES[case_id].prism_stat(PrismRun(GOLDEN, {}))


def test_k6_prism_stat() -> None:
    outcome = AppendOutcome(
        writers=8,
        appended=80000,
        lost=40000,
        torn=2,
        duplicated=1,
        out_of_order=0,
        foreign=0,
        lost_share=0.5,
        by_node=[],
        witness={},
    )
    run = phase_run("append", hazards=PhaseHazards(append=outcome))
    assert CASES[K6].prism_stat(run) == Count(40000, 80000)
    with pytest.raises(ValueError, match="^phase append has no append outcome$"):
        CASES[K6].prism_stat(phase_run("append"))


@dataclass(frozen=True)
class Scripted(Ctx):
    """A Ctx whose `run` keeps each argv and hands it to `act`, which stands in for
    the work script's processes and returns their stdouts."""

    act: Callable[[list[str]], list[bytes]]
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, argv: Sequence[str]) -> list[bytes]:
        self.argvs.append(list(argv))
        return self.act(list(argv))


def scripted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    act: Callable[[list[str]], list[bytes]],
) -> Scripted:
    monkeypatch.setenv("PATH", "/usr/bin")
    return Scripted(tmp_path, tmp_path, tmp_path, f"/opt/bin/{tool}", [], 0, act)


def lead(script: str) -> list[str]:
    """The words before a work script's own arguments."""
    return ["env", "PATH=/opt/bin:/usr/bin", "bash", str(SCRIPTS / script)]


@pytest.mark.parametrize(("control", "journal"), [(False, "wal"), (True, "delete")])
def test_k4_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: bool, journal: str
) -> None:
    doc = (
        b'{"tool": "sqlite_txn.sh", "format": 1, "writer": 0, "txns": 2000, '
        b'"wall_ns": 4100000001, "baseline_ns": 3000000, "per_txn_ns": 2048500}\n'
    )
    ctx = scripted(tmp_path, monkeypatch, "sqlite3", lambda argv: [doc])
    assert CASES[K4].tool_stat(ctx, control) == 2048500.0005
    [argv] = ctx.argvs
    db = Path(argv[5])
    assert (db.parent.parent, db.name, db.parent.exists()) == (
        tmp_path,
        "txn.db",
        False,
    )
    assert argv == [
        *lead("sqlite_txn.sh"),
        *["txns", str(db), "2000", "256", journal, "full"],
    ]


TXN_DOC = (
    b'{"tool": "sqlite_txn.sh", "format": 1, "writer": 0, "txns": %d, '
    b'"wall_ns": %d, "baseline_ns": 3000000, "per_txn_ns": 0}\n'
)


@pytest.mark.parametrize(("control", "journal"), [(False, "wal"), (True, "delete")])
def test_host_readers_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: bool, journal: str
) -> None:
    case = ratio_case(HOST)
    assert case.params == {
        "share": "host",
        "journal": "wal",
        "synchronous": "full",
        "readers_per_rank": 4,
        "txns_per_rank": 2000,
        "row_size": 256,
        "duration_s": None,
    }
    latency = GOLDEN.phases[0].latency.model_copy(update={"mean_ns": 604293.0})
    assert case.prism_stat(phase_run("txn", latency=latency)) == 604293.0
    ctx = scripted(
        tmp_path, monkeypatch, "sqlite3", lambda argv: [TXN_DOC % (2000, 1303000000)]
    )
    assert case.tool_stat(ctx, control) == 650000.0
    [argv] = ctx.argvs
    db = Path(argv[5])
    assert (db.parent.parent, db.name, db.parent.exists()) == (
        tmp_path,
        "txn.db",
        False,
    )
    assert argv == [
        *lead("sqlite_txn.sh"),
        *["txns", str(db), "2000", "256", journal, "full", "--readers", "4"],
    ]


@pytest.mark.parametrize(("control", "journal"), [(False, "wal"), (True, "delete")])
def test_sessions_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: bool, journal: str
) -> None:
    case = ratio_case(SESSIONS)
    assert case.params == {
        "share": "private",
        "journal": "wal",
        "synchronous": "full",
        "sessions_per_rank": 8,
        "txns_per_rank": 500,
        "row_size": 256,
        "duration_s": None,
    }
    latency = GOLDEN.phases[0].latency.model_copy(update={"mean_ns": 1581515.5})
    assert case.prism_stat(phase_run("txn", latency=latency)) == 1581515.5
    # Seven streams take 1 ms per transaction and one 9 ms, so the mean is 2 ms
    # where the median would be 1 ms.
    walls = iter([1, 1, 1, 1, 1, 1, 1, 9])
    ctx = scripted(
        tmp_path,
        monkeypatch,
        "sqlite3",
        lambda argv: [TXN_DOC % (500, 3000000 + 500000000 * next(walls))],
    )
    assert case.tool_stat(ctx, control) == 2000000.0
    dbs = sorted(Path(argv[5]) for argv in ctx.argvs)
    assert len({db.parent for db in dbs}) == 8
    for db in dbs:
        assert (db.parent.parent, db.name, db.parent.exists()) == (
            tmp_path,
            "txn.db",
            False,
        )
    assert sorted(ctx.argvs) == [
        [*lead("sqlite_txn.sh"), "txns", str(db), "500", "256", journal, "full"]
        for db in dbs
    ]


def commit(db: Path, sql: str, *rows: tuple[int, int]) -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(sql)
        conn.executemany("INSERT INTO rows VALUES (?, ?, x'00')", rows)
        conn.commit()


def every_row(*but: tuple[int, int]) -> list[tuple[int, int]]:
    return [(w, i) for w in range(8) for i in range(500) if (w, i) not in but]


# Drops the index from the schema and keeps its pages, so integrity_check reports
# a page that is never used.
ORPHAN_INDEX = """CREATE INDEX idx ON rows(i);
PRAGMA writable_schema = ON;
DELETE FROM sqlite_master WHERE name = 'idx';"""


@pytest.mark.parametrize(
    ("sql", "rows", "faults"),
    [
        ("UPDATE counter SET n = 4000", every_row(), 0),
        ("UPDATE counter SET n = 3998", every_row((3, 17)) + [(5, 2)], 4),
        ("UPDATE counter SET n = 4001", every_row() + [(8, 0), (0, 500)], 3),
        ("DELETE FROM counter", every_row(), 1),
        ("UPDATE counter SET n = NULL", every_row(), 1),
        ("UPDATE counter SET n = 'lost'", every_row(), 4000),
        (f"UPDATE counter SET n = 4000; {ORPHAN_INDEX}", every_row(), 1),
    ],
    ids=[
        "clean",
        "lost-missing-repeat",
        "extra-unwritten",
        "no-counter",
        "null-counter",
        "text-counter",
        "integrity",
    ],
)
def test_k5_census_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sql: str,
    rows: list[tuple[int, int]],
    faults: int,
) -> None:
    def writers(argv: list[str]) -> list[bytes]:
        commit(Path(argv[5]), sql, *rows)
        return [b'{"writer": %d, "txns": 500}\n' % w for w in range(8)]

    ctx = scripted(tmp_path, monkeypatch, "sqlite3", writers)
    assert CASES[K5].tool_stat(ctx, False) == Count(faults, 4000)
    [argv] = ctx.argvs
    db = Path(argv[5])
    assert (db.parent.parent, db.name, db.parent.exists()) == (
        tmp_path,
        "shared.db",
        False,
    )
    assert argv == [
        *lead("sqlite_txn.sh"),
        *["txns", str(db), "500", "256", "delete", "full", "--writer", "env"],
    ]


def test_k5_census_of_a_broken_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def junk(argv: list[str]) -> list[bytes]:
        Path(argv[5]).write_bytes(b"not a database " * 300)
        return [b'{"writer": 0, "txns": 500}\n']

    ctx = scripted(tmp_path, monkeypatch, "sqlite3", junk)
    with pytest.raises(ValueError, match=" file is not a database$") as err:
        CASES[K5].tool_stat(ctx, False)
    assert str(err.value).startswith(f"census of {ctx.argvs[0][5]}: ")


def record(writer: int, seq: int, pad: bytes = b"x" * 495) -> bytes:
    return b"W%05d:%08d:%s\n" % (writer, seq, pad)


@pytest.mark.parametrize(
    ("control", "flags"), [(False, []), (True, ["--mode", "overwrite"])]
)
def test_k6_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: bool, flags: list[str]
) -> None:
    log = [
        record(0, 0),
        record(0, 1, b"x" * 494 + b"y"),  # torn, so record 1 of writer 0 is lost
        record(1, 0),
        record(1, 0),
        record(9, 0),
        record(0, 2),
        record(1, 1, b"x" * 494),  # short, so record 1 of writer 1 is lost
    ]

    def writers(argv: list[str]) -> list[bytes]:
        Path(argv[5]).write_bytes(b"".join(log))
        return [b'{"id": 0, "records": 3}\n', b'{"id": 1, "records": 2}\n']

    ctx = scripted(tmp_path, monkeypatch, "bash", writers)
    assert CASES[K6].tool_stat(ctx, control) == Count(2, 5)
    [argv] = ctx.argvs
    assert (
        argv
        == [*lead("append_race.sh"), "write", argv[5], "env", "10000", "512"] + flags
    )
    assert Path(argv[5]).parent.parent == tmp_path


@pytest.mark.parametrize(
    ("control", "flags"), [(False, []), (True, ["--mode", "early"])]
)
@pytest.mark.parametrize(
    ("counter", "owner", "count"),
    [("7993", "", Count(7 + 3, 8000)), ("8001", "4242\n", Count(1 + 3 + 1, 8000))],
)
def test_k7_tool_stat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control: bool,
    flags: list[str],
    counter: str,
    owner: str,
    count: Count,
) -> None:
    """The tool counts by PRISM's rule: each update the counter misses or has
    beyond the increments, each overlap the copies found, and a slot left
    marked."""

    def writers(argv: list[str]) -> list[bytes]:
        d = Path(argv[5])
        assert (d / "counter").read_text() == "0\n"
        assert (d / "owner").read_text() == ""
        (d / "counter").write_text(f"{counter}\n")
        (d / "owner").write_text(owner)
        lines = [b'{"ops": 2000, "overlaps": %d}\n' % n for n in (0, 1, 2, 0)]
        return [b"".join(lines)]

    ctx = scripted(tmp_path, monkeypatch, "flock", writers)
    assert CASES[K7].tool_stat(ctx, control) == count
    [argv] = ctx.argvs
    assert argv == [*lead("flock_count.sh"), "inc", argv[5], "2000", *flags]
    assert Path(argv[5]).parent == tmp_path


def test_k7_needs_two_writers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One copy of flock_count.sh loses no update with or without the lock, so a
    tool run of one copy fails the case, and PRISM runs need 2 ranks."""
    doc = b'{"ops": 2000, "overlaps": 0}\n'
    ctx = scripted(tmp_path, monkeypatch, "flock", lambda argv: [doc])
    with pytest.raises(
        cases.RunFailed,
        match="^the case needs 2 copies of flock_count.sh, and 1 ran; "
        "give --tool-prefix local:2$",
    ):
        CASES[K7].tool_stat(ctx, False)
    assert CASES[K7].min_ranks == 2


def test_tail_tool_stat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = {"role": "writer", "published": [[0, 1.5]]}
    readers = [
        {"role": "reader", "seen": [], "missed": 3, "torn": 1, "generations": 100},
        {"role": "reader", "seen": [], "missed": 1, "torn": 0, "generations": 100},
    ]
    docs = [json.dumps(doc).encode() + b"\n" for doc in [writer, *readers]]
    ctx = scripted(tmp_path, monkeypatch, "tail", lambda argv: docs)
    assert CASES[TAIL].tool_stat(ctx, False) == Count(4, 200)
    [argv] = ctx.argvs
    log = Path(argv[5])
    assert (log.parent.parent, log.name, log.parent.exists()) == (
        tmp_path,
        "board",
        False,
    )
    assert argv == [
        *lead("tail_follow.sh"),
        *["env", str(log), "100", "16", "1024", "0.1", "130"],
    ]


def test_control_beds_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tmpfs = MountEntry("/dev/shm", "tmpfs", "tmpfs", {})
    monkeypatch.setattr(kit, "mount_entry", lambda mountinfo, path: tmpfs)
    argv = ["run", K4, "--target", str(tmp_path), "--out", str(tmp_path / "out")]
    assert kit.main([*argv, "--control"]) == 2
    assert capsys.readouterr().err == (
        f"xcheck: case {K4}: the control is valid on ext4, xfs, btrfs, nfs, nfs4, "
        "lustre only, and the target is tmpfs\n"
    )


def latency_run(**phases: tuple[float, int]) -> PrismRun:
    """A run with one phase per keyword, each with its mean latency and op count."""
    golden = GOLDEN.phases[0]
    made = [
        golden.model_copy(
            update={
                "name": name,
                "latency": golden.latency.model_copy(update={"mean_ns": m, "n": n}),
            }
        )
        for name, (m, n) in phases.items()
    ]
    return PrismRun(GOLDEN.model_copy(update={"phases": made}), {})


def test_eventlog_record_ns() -> None:
    run = latency_run(append=(41000, 2000), seal=(9e6, 1))
    assert ratio_case(APPEND).prism_stat(run) == 41000.0
    run = latency_run(append=(41000, 2000), sync=(3.1e6, 125), seal=(9e6, 1))
    assert ratio_case(SYNC_EVERY).prism_stat(run) == 234750.0


def test_eventlog_p50_ns() -> None:
    run = PrismRun(with_phase("append", 2384), {})
    assert ratio_case(BUFFERED).prism_stat(run) == 2384.0
    run = PrismRun(with_phase("seal", 47422), {})
    assert ratio_case(SEAL).prism_stat(run) == 47422.0


def eventlog_doc(write_mean: float, writes: int, sync_mean: float, syncs: int) -> str:
    clat = {"N": writes, "mean": write_mean, "percentile": {"50.000000": 2304}}
    idle = {"total_ios": 0, "clat_ns": {"N": 0, "mean": 0.0, "percentile": {}}}
    sync = {"total_ios": syncs, "lat_ns": {"N": syncs, "mean": sync_mean}}
    job = {
        "read": idle,
        "write": {"total_ios": writes, "clat_ns": clat},
        "trim": idle,
        "sync": sync,
    }
    return json.dumps({"jobs": [job]})


@pytest.mark.parametrize(
    ("case_id", "control", "doc", "flush", "want"),
    [
        (APPEND, False, eventlog_doc(41000, 2000, 1.9e6, 2000), "fdatasync=1", 1941000),
        (APPEND, True, eventlog_doc(41000, 2000, 1.9e6, 1000), "fdatasync=2", 991000),
        (SYNC_EVERY, False, eventlog_doc(40000, 2000, 3.2e6, 125), "fsync=16", 240000),
        (SYNC_EVERY, True, eventlog_doc(40000, 2000, 3.2e6, 250), "fsync=8", 440000),
        (BUFFERED, False, eventlog_doc(2400, 2000, 0.0, 0), "", 2304),
    ],
)
def test_eventlog_fio_stat(
    tmp_path: Path, case_id: str, control: bool, doc: str, flush: str, want: float
) -> None:
    fio = stand_in(tmp_path / "fio", f"echo '{doc}'")
    ctx = ctx_for(tmp_path, fio)
    assert ratio_case(case_id).tool_stat(ctx, control) == want
    job = ctx.out / f"{case_id.removeprefix('swarm.eventlog/')}.fio"
    args = Path(f"{fio}.args").read_text().split()
    assert args == ["--output-format=json+", str(job)]
    lines = job.read_text().splitlines()
    log = Path(lines[9].removeprefix("filename="))
    assert lines == [
        f"; written by tools/xcheck for case {case_id}",
        "[global]",
        "ioengine=psync",
        "rw=write",
        "bs=4k",
        "size=8000k",
        "create_on_open=1",
        "fallocate=none",
        "scramble_buffers=0",
        f"filename={log}",
        flush,
        "[append]",
    ]
    assert (log.name, log.parent.parent, log.parent.exists()) == (
        "log",
        ctx.run_dir,
        False,
    )


# Runs the seal's prepare, the seal, and the start command once with sh, lists the
# files they left, and writes a hyperfine v2 document of 10 runs of each command.
SEAL_HYPERFINE = """\
prepare=$(sed -n '/--prepare/{n;p;q;}' "$0.args")
out=$(sed -n '/--export-json/{n;p;}' "$0.args")
sh -c "$prepare" && sh -c "$(tail -n 2 "$0.args" | head -n 1)" || exit 1
sh -c "$(tail -n 1 "$0.args")" || exit 1
dir=${prepare##*> }
cd "${dir%/seg.open}" && wc -c * > "$0.files"
cat > "$out" <<'EOF'
{"schema_version": 2, "results": [{"measurements": [
 {"time_wall_clock": {"value": 0.0412}}, {"time_wall_clock": {"value": 0.0398}},
 {"time_wall_clock": {"value": 0.0405}}, {"time_wall_clock": {"value": 0.0440}},
 {"time_wall_clock": {"value": 0.0391}}, {"time_wall_clock": {"value": 0.0420}},
 {"time_wall_clock": {"value": 0.0402}}, {"time_wall_clock": {"value": 0.0950}},
 {"time_wall_clock": {"value": 0.0409}}, {"time_wall_clock": {"value": 0.0415}}
]}, {"measurements": [
 {"time_wall_clock": {"value": 0.0020}}, {"time_wall_clock": {"value": 0.0022}},
 {"time_wall_clock": {"value": 0.0019}}, {"time_wall_clock": {"value": 0.0021}},
 {"time_wall_clock": {"value": 0.0023}}, {"time_wall_clock": {"value": 0.0022}},
 {"time_wall_clock": {"value": 0.0020}}, {"time_wall_clock": {"value": 0.0024}},
 {"time_wall_clock": {"value": 0.0021}}, {"time_wall_clock": {"value": 0.0022}}
]}]}
EOF"""


@pytest.mark.parametrize(("control", "size"), [(False, 4194304), (True, 8388608)])
def test_eventlog_seal_stat(tmp_path: Path, control: bool, size: int) -> None:
    hyperfine = stand_in(tmp_path / "hyperfine", SEAL_HYPERFINE)
    ctx = ctx_for(tmp_path, hyperfine)
    assert ratio_case(SEAL).tool_stat(ctx, control) == 38_800_000
    args = Path(f"{hyperfine}.args").read_text().splitlines()
    d = Path(args[-5].removeprefix(f"head -c {size} /dev/urandom > ")).parent
    assert args == [
        *["--shell", "sh", "--runs", "10", "--export-json"],
        str(ctx.out / "seal-hf.json"),
        "--prepare",
        f"head -c {size} /dev/urandom > {d}/seg.open",
        *["--prepare", ":"],
        f"sync {d}/seg.open && mv {d}/seg.open {d}/seg.$$ && printf '%s\\n' "
        + f"'S 000000 0000000000 0000000000 00001024 000004194304' >> {d}/manifest "
        + f"&& : > {d}/next.$$",
        "sync --version > /dev/null && mv --version > /dev/null",
    ]
    assert (d.parent, d.exists()) == (ctx.run_dir, False)
    files = Path(f"{hyperfine}.files").read_text().split()
    assert [re.sub(r"\.\d+$", ".N", f) for f in files] == [
        "53",
        "manifest",
        "0",
        "next.N",
        str(size),
        "seg.N",
        str(size + 53),
        "total",
    ]


@pytest.mark.parametrize("case_id", STAT_EVENTS)
def test_stat_event_prism_stat(case_id: str) -> None:
    stale = StaleRead(
        method="name stat",
        polls=100,
        first_try_stale=97,
        first_try_stale_share=0.97,
        timeouts=4,
        delay_p50_ns=3_020_000_000,
        delay_p99_ns=None,
        delay_max_ns=None,
        delay_censored=["p99", "max"],
        pollers=1,
        poller_spread=None,
        witness=None,
    )
    run = phase_run("visibility", hazards=PhaseHazards(stale_read=stale))
    assert CASES[case_id].prism_stat(run) == Count(97, 100)
    with pytest.raises(
        ValueError, match="^phase visibility has no stale_read outcome$"
    ):
        CASES[case_id].prism_stat(phase_run("visibility"))


def poll_docs(late: int, **poller: int) -> list[bytes]:
    """The changer's and two pollers' documents of `visibility_poll.sh`, each
    poller with the counts of `poller`, and the changer `late` rounds late."""
    changer = {"role": "changer", "rounds": 100, "late": late}
    polled = {"role": "poller", "rounds": 100, "late": 0, **poller}
    return [json.dumps(doc).encode() + b"\n" for doc in [changer, polled, polled]]


@pytest.mark.parametrize(("case_id", "event"), STAT_EVENTS.items())
def test_stat_event_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, event: str
) -> None:
    monkeypatch.setattr("xcheck.cases.time.time", lambda: 1000.7)
    docs = poll_docs(0, first_try_stale=3, missed=1)
    ctx = scripted(tmp_path, monkeypatch, "bash", lambda argv: docs)
    assert CASES[case_id].tool_stat(ctx, False) == Count(6, 200)
    [argv] = ctx.argvs
    d = Path(argv[4])
    assert (d.parent, d.exists()) == (tmp_path, False)
    assert argv == [
        *lead("visibility_poll.sh"),
        *[str(d), "100", event, "stat", "1010", "4", "2"],
    ]


@pytest.mark.parametrize(("control", "pattern"), [(False, "dirmtime"), (True, "stat")])
def test_nested_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: bool, pattern: str
) -> None:
    monkeypatch.setattr("xcheck.cases.time.time", lambda: 1000.7)
    docs = poll_docs(0, first_try_stale=100, missed=99)
    ctx = scripted(tmp_path, monkeypatch, "bash", lambda argv: docs)
    assert CASES[NESTED].tool_stat(ctx, control) == Count(198, 200)
    [argv] = ctx.argvs
    assert argv == [
        *lead("visibility_poll.sh"),
        *[argv[4], "100", "nested_create", pattern, "1010", "2.5", "0.5"],
    ]


def test_visibility_tool_stat_refuses_late_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = poll_docs(2, first_try_stale=0, missed=0)
    ctx = scripted(tmp_path, monkeypatch, "bash", lambda argv: docs)
    with pytest.raises(ValueError, match="^visibility_poll.sh began 2 rounds late$"):
        CASES[NESTED].tool_stat(ctx, False)


def test_agent_tools_call_prism_stat() -> None:
    """The median call less the median spawn of `true`."""
    golden = GOLDEN.phases[0]
    phases = [
        golden.model_copy(
            update={"name": name, "latency": golden.latency.model_copy(update=update)}
        )
        for name, update in [
            ("op-view", {"p50_ns": 2_100_000}),
            ("spawn", {"p50_ns": 600_000}),
        ]
    ]
    run = PrismRun(GOLDEN.model_copy(update={"phases": phases}), {})
    assert ratio_case("agent.tools/view-warm").prism_stat(run) == 1_500_000


def test_agent_tools_herd_prism_stat() -> None:
    raws = {"r0-op-test": {"burst_ns": [41_000_000, 39_000_000, 44_000_000]}}
    run = PrismRun(GOLDEN, raws)
    assert ratio_case("agent.tools/test-herd16").prism_stat(run) == 41_000_000


def tools_env(tmp_path: Path) -> list[str]:
    """The env words of a reference child, as `scripted` sets PATH."""
    env = child_env(path="/usr/bin", home=str(tmp_path / "home"), seed=0)
    return [f"{k}={v}" for k, v in env.items()]


def clone(tmp_path: Path, ws: str) -> list[str]:
    return [
        *["env", "-i", *tools_env(tmp_path), "git", "-c", "core.hooksPath=/dev/null"],
        *["clone", "--quiet", "--no-hardlinks", str(tmp_path / "hub.git"), ws],
    ]


@pytest.fixture
def small_tree(tree_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan the `agent.tools` cases' lines on the test tree `small@1` in place of
    their `repo-medium@1`, whose text takes seconds to build."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    monkeypatch.setattr(
        cases,
        "repo_shape",
        lambda _, seed, content: repo_shape("small@1", seed, content),
    )


VIEWS = [
    "cat p000/t0001.txt",
    "cat p000/t0001.txt",
    "sed -n 1,40p p002/p002/__init__.py",
    "sed -n 1,40p p000/test_m0000.py",
    "cat p000/test_m0000.py",
]


def hyperfine_run(argv: list[str]) -> list[bytes]:
    """Stand in for hyperfine: write the export file of five commands whose 3 runs
    have medians 2.05, 1.90, 2.30, 1.95 and 2.15 ms, and of `true`, 0.58 ms."""
    if "--export-json" in argv:
        medians = [0.00205, 0.00190, 0.00230, 0.00195, 0.00215, 0.00058]
        results = [
            {"measurements": [{"time_wall_clock": {"value": v}} for v in runs]}
            for m in medians
            for runs in [[m - 0.0001, m, m + 0.0003]]
        ]
        doc = {"schema_version": 2, "results": results}
        Path(argv[argv.index("--export-json") + 1]).write_text(json.dumps(doc))
    return [b""]


@pytest.mark.parametrize("control", [False, True])
def test_agent_tools_call_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_tree: None, control: bool
) -> None:
    """The median of the five commands' medians less the median of `true`, from
    hyperfine runs of the planned lines, each run twice by the control, in a clone
    that is removed after. The lines are planned on `small@1`."""
    ctx = scripted(tmp_path, monkeypatch, "hyperfine", hyperfine_run)
    case = ratio_case("agent.tools/view-warm")
    assert case.tool_stat(ctx, control) == 1_470_000
    [cloned, timed] = ctx.argvs
    ws = Path(cloned[-1])
    assert (ws.name, ws.parent.parent, ws.parent.exists()) == ("0", tmp_path, False)
    assert cloned == clone(tmp_path, str(ws))
    lines = [f"{v}; {v}" if control else v for v in VIEWS]
    assert timed == [
        *["env", "-i", "-C", str(ws), *tools_env(tmp_path), "/opt/bin/hyperfine"],
        *["-N", "--runs", "3", "--warmup", "1", "--output=pipe"],
        *["--export-json", str(tmp_path / "tools-view-hf.json")],
        *[f"/bin/sh -c '{line}'" for line in lines],
        "true",
    ]


TESTS = [
    "python3 -m unittest -q p001.p000.test_m0000",
    "python3 -m unittest -q p000.test_m0000",
    "python3 -m unittest -q p000.test_m0000",
]


@pytest.mark.parametrize("control", [False, True])
def test_agent_tools_herd_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_tree: None, control: bool
) -> None:
    """The median makespan of one herd.sh run per planned line, in order, each of
    16 copies in their own clones, with a node-local RUNDIR. The lines are planned
    on `small@1`."""
    makespans = iter([40_000_000, 45_000_000, 38_000_000])

    def act(argv: list[str]) -> list[bytes]:
        if any(word.endswith("herd.sh") for word in argv):
            return [json.dumps({"makespan_ns": next(makespans)}).encode()]
        return [b""]

    ctx = scripted(tmp_path, monkeypatch, "xargs", act)
    case = ratio_case("agent.tools/test-herd16")
    assert case.tool_stat(ctx, control) == 40_000_000
    root = Path(ctx.argvs[0][-1]).parent
    assert (root.parent, root.exists()) == (tmp_path, False)
    assert ctx.argvs[:16] == [clone(tmp_path, f"{root}/{i}") for i in range(16)]
    herds = ctx.argvs[16:]
    rundirs = [Path(argv[-5]) for argv in herds]
    assert {d.parent for d in rundirs} == {Path(tempfile.gettempdir())}
    lines = [f"{t}; {t}" if control else t for t in TESTS]
    assert herds == [
        [
            *["env", "-i", *tools_env(tmp_path), f"HERD_CWD_ROOT={root}"],
            *["bash", str(SCRIPTS / "herd.sh"), "xargs", "16", str(d)],
            *["--", "/bin/sh", "-c", line],
        ]
        for d, line in zip(rundirs, lines, strict=True)
    ]


@pytest.mark.parametrize(("case_id", "change"), FORUMS.items())
def test_forum_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, change: str
) -> None:
    """Bad reads are torn and older ones, in reads and readers that timed out,
    summed over readers."""
    docs = [
        {"role": "writer", "generations": 60},
        {"role": "reader", "reads": 2400, "torn": 3, "older": 1, "timed_out": 0},
        {"role": "reader", "reads": 900, "torn": 0, "older": 0, "timed_out": 1},
    ]
    out = [json.dumps(doc).encode() + b"\n" for doc in docs]
    ctx = scripted(tmp_path, monkeypatch, "cp", lambda argv: out)
    assert CASES[case_id].tool_stat(ctx, False) == Count(4, 3301)
    [argv] = ctx.argvs
    board = Path(argv[4])
    assert (board.parent.parent, board.name, board.parent.exists()) == (
        tmp_path,
        "board",
        False,
    )
    assert argv == [
        *lead("copy_board.sh"),
        *[str(board), "60", "4", "1024", change, "0.05", "90"],
    ]


def test_history_store(tmp_path: Path) -> None:
    """One empty directory per attempt and past attempt of publishers 0 and 1, all
    in `attempts`."""
    ctx = ctx_for(tmp_path, tmp_path / "hyperfine")
    ratio_case(HISTORY).prepare(ctx)
    attempts = ctx.run_dir / "attempts"
    names = [f"p{p}-{leaf}" for p in (0, 1) for leaf in ("a0", "a1")]
    names += [f"p{p}-h{m}" for p in (0, 1) for m in range(62)]
    assert sorted(e.name for e in attempts.iterdir()) == sorted(names)
    assert [e for e in attempts.rglob("*") if not e.is_dir()] == []
    assert list(attempts.glob("*/*")) == []


def test_key_dirs_store(tmp_path: Path) -> None:
    """Entry i of publisher k sits in d<(i + k) mod 4>: past attempt m and attempt
    n are entries m and n."""
    ctx = ctx_for(tmp_path, tmp_path / "hyperfine")
    ratio_case(KEY_DIRS).prepare(ctx)
    attempts = ctx.run_dir / "attempts"
    assert sorted(e.name for e in attempts.iterdir()) == ["d0", "d1", "d2", "d3"]
    entries = {e.relative_to(attempts).as_posix() for e in attempts.glob("*/*")}
    assert len(entries) == 128
    assert {e.split("/")[0] for e in entries} == {"d0", "d1", "d2", "d3"}
    sizes = [len(list((attempts / d).iterdir())) for d in ("d0", "d1", "d2", "d3")]
    assert sizes == [32, 34, 32, 30]
    assert {"d0/p0-a0", "d1/p0-a1", "d1/p1-a0", "d2/p1-a1", "d3/p1-h2"} <= entries
    assert {"d0/p0-h0", "d1/p0-h61", "d0/p1-h3"} <= entries


@pytest.mark.parametrize(
    ("case_id", "control", "limit", "export"),
    [
        (HISTORY, False, ["-mindepth", "1", "-maxdepth", "1"], "history-hf.json"),
        (KEY_DIRS, False, ["-mindepth", "1", "-maxdepth", "2"], "key_dirs-hf.json"),
        (HISTORY, True, [], "history-hf.json"),
        (KEY_DIRS, True, [], "key_dirs-hf.json"),
    ],
)
def test_history_tool_stat(
    tmp_path: Path, case_id: str, control: bool, limit: list[str], export: str
) -> None:
    """The median walk less the median start, from 3 runs of each after 1 warm-up,
    with hyperfine's JSON named by the case, so the two cases keep their own."""
    hyperfine = stand_in(tmp_path / "hyperfine", HYPERFINE)
    ctx = ctx_for(tmp_path, hyperfine)
    assert ratio_case(case_id).tool_stat(ctx, control) == 18_500_000
    attempts = ctx.run_dir / "attempts"
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        *["-N", "--runs", "3", "--warmup", "1", "--export-json"],
        str(ctx.out / export),
        " ".join(["find", str(attempts), *limit, "-printf", "'%s\\n'"]),
        f"find {attempts} -maxdepth 0 -printf '%s\\n'",
    ]


def test_reap_prism_stat() -> None:
    """The removals that met ENOTEMPTY, in those and the removals that completed."""
    left = Leftovers(fallbacks=0, retries=0, silly_renamed=2, enotempty=3, witness="a2")
    run = phase_run("reap", ops=5, hazards=PhaseHazards(leftovers=left))
    assert CASES[REAP].prism_stat(run) == Count(3, 8)
    with pytest.raises(ValueError, match="^phase reap has no leftovers$"):
        CASES[REAP].prism_stat(phase_run("reap", ops=8))
    with pytest.raises(KeyError, match="reap"):
        CASES[REAP].prism_stat(phase_run("evaluate"))


def test_reap_prepare(tmp_path: Path) -> None:
    """The seeded tree of the case's 10 files and its receipt, one line per file."""
    ctx = ctx_for(tmp_path, tmp_path / "rm")
    CASES[REAP].prepare(ctx)
    src = ctx.run_dir / "src"
    files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file())
    assert files == ["MANIFEST", *(f"d0000/f{k:08d}" for k in range(10))]
    lines = (src / "MANIFEST").read_text().splitlines()
    assert [line.split()[:2] for line in lines] == [
        [f"d0000/f{k:08d}", str((src / f"d0000/f{k:08d}").stat().st_size)]
        for k in range(10)
    ]
    assert sum(int(line.split()[1]) for line in lines) == 40960
    assert lines[0] == (
        "d0000/f00000000 2744 966cb048868821426154aede1f742ac2e9d59dc3735c920f53865c7"
        "d4da97a8877f8cc6e7f7029796fa5015033f3f09807df858fcc9819c6121fcc1b0190a50e"
    )


@pytest.mark.parametrize(
    ("control", "flags"), [(False, []), (True, ["--mode", "release"])]
)
def test_reap_tool_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: bool, flags: list[str]
) -> None:
    doc = {"tool": "reap_holder.sh", "removes": 8, "failed": 3}
    ctx = scripted(tmp_path, monkeypatch, "rm", lambda argv: [json.dumps(doc).encode()])
    assert CASES[REAP].tool_stat(ctx, control) == Count(3, 8)
    [argv] = ctx.argvs
    d = Path(argv[5])
    assert (d.parent, d.exists()) == (tmp_path, False)
    assert argv == [*lead("reap_holder.sh"), str(tmp_path / "src"), str(d), "8", *flags]


@pytest.mark.parametrize(("control", "count"), [(False, ""), (True, " count=1")])
def test_blob_tool_stat(tmp_path: Path, control: bool, count: str) -> None:
    """The median refresh less the median start, from 5 runs of each after 1
    warm-up."""
    hyperfine = stand_in(tmp_path / "hyperfine", HYPERFINE)
    ctx = ctx_for(tmp_path, hyperfine)
    assert ratio_case(BLOB).tool_stat(ctx, control) == 18_500_000
    p = ctx.run_dir / "p0"
    read = (
        f"cat {p}/CURRENT > /dev/null; cat {p}/a0/MANIFEST > /dev/null; "
        f"dd if={p}/a0/d0000/f00000000 of=/dev/null bs=1M status=none{count}"
    )
    start = (
        "cat /dev/null > /dev/null; cat /dev/null > /dev/null; "
        "dd if=/dev/null of=/dev/null bs=1M status=none"
    )
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        *["-N", "--runs", "5", "--warmup", "1", "--export-json"],
        str(ctx.out / "blob-refresh-hf.json"),
        f"sh -c '{read}'",
        f"sh -c '{start}'",
    ]


HARNESS = {
    "harness": "home",
    "agents_per_rank": 1,
    "db": "agent",
    "hooks_per_call": 1,
    "state_every": 1,
    "think_scale": 0,
    "iterations": 200,
    "duration_s": None,
}
# The db part's sync flushes the journal of the turn's other changes too.
QUIET = HARNESS | {"records_per_call": 0, "hooks_per_call": 0, "state_every": 0}


@pytest.mark.parametrize(
    ("case_id", "params", "want"),
    [
        (PARTS[0], HARNESS, 665261.985),
        (PARTS[1], HARNESS, 86253767.495),
        (PARTS[2], QUIET, 31086154.84),
        (PARTS[3], HARNESS, 12047064.095),
    ],
)
def test_harness_prism_stat(case_id: str, params: dict[str, Any], want: float) -> None:
    case = ratio_case(case_id)
    assert case.params == params
    parts = {
        "db": {"ops": 200, "ns": 6217230968},
        "hooks": {"ops": 200, "ns": 17250753499},
        "state": {"ops": 200, "ns": 2409412819},
        "tools": {"ops": 200, "ns": 22349171199},
        "transcript": {"ops": 400, "ns": 133052397},
    }
    steady = {"agent_ops": [200], "turn_part_ns": parts}
    assert case.prism_stat(PrismRun(GOLDEN, {"r0-steady": steady})) == want


# Saves its arguments, runs each command once as hyperfine -N would, with the
# --input file on stdin, keeps the first one's stdout and a copy of the run dir
# made then, and writes a hyperfine v2 document whose commands take 3 ms and 1 ms
# on average.
HARNESS_HYPERFINE = """\
import json, shlex, shutil, subprocess, sys
args = sys.argv[1:]
with open(sys.argv[0] + ".args", "w") as f:
    f.write("\\n".join(args) + "\\n")
at = args.index("--export-json")
commands = args[at + 2 :]
stdin = args[args.index("--input") + 1] if "--input" in args else "/dev/null"
outs = []
for command in commands:
    with open(stdin, "rb") as f:
        argv = shlex.split(command)
        done = subprocess.run(argv, stdin=f, capture_output=True, check=True)
        outs.append(done.stdout)
with open(sys.argv[0] + ".stdout", "wb") as f:
    f.write(outs[0])
shutil.copytree({run_dir!r}, sys.argv[0] + ".snap")
times = [[0.004, 0.002], [0.0012, 0.0008]][: len(commands)]
results = [
    {{"measurements": [{{"time_wall_clock": {{"value": v}}}} for v in t]}}
    for t in times
]
with open(args[at + 1], "w") as f:
    json.dump({{"schema_version": 2, "results": results}}, f)
"""


def harness_run(tmp_path: Path, case_id: str, control: bool) -> tuple[float, Path]:
    """Run the tool side of `case_id` with HARNESS_HYPERFINE, and return its
    statistic and the stand-in's path."""
    hyperfine = tmp_path / "hyperfine"
    ctx = ctx_for(tmp_path, hyperfine)
    hyperfine.write_text(
        f"#!{sys.executable}\n" + HARNESS_HYPERFINE.format(run_dir=str(ctx.run_dir))
    )
    hyperfine.chmod(0o755)
    stat = ratio_case(case_id).tool_stat(ctx, control)
    assert list(ctx.run_dir.iterdir()) == []
    return stat, hyperfine


def snapped(hyperfine: Path) -> Path:
    """The one directory a tool side made in the run dir, as the stand-in copied
    it."""
    [d] = Path(f"{hyperfine}.snap").iterdir()
    return d


def hf_args(hyperfine: Path, part: str) -> list[str]:
    return [
        *["-N", "--runs", "200"],
        *["--export-json", str(hyperfine.parent / f"out/harness-{part}-hf.json")],
    ]


@pytest.mark.parametrize(
    ("control", "work"),
    [
        (False, "printf '%s\\n' {a} >> {log}; printf '%s\\n' {o} >> {log}"),
        (True, "exec 3>> {log}; printf '%s\\n' {a} >&3; printf '%s\\n' {o} >&3"),
    ],
    ids=["reopen", "one-open"],
)
def test_harness_transcript_tool_stat(tmp_path: Path, control: bool, work: str) -> None:
    stat, hyperfine = harness_run(tmp_path, PARTS[0], control)
    assert stat == 2_000_000
    d = snapped(hyperfine)
    assert (d / "session.jsonl").read_bytes() == b"a" * 319 + b"\n" + b"o" * 999 + b"\n"
    log = tmp_path / "run" / d.name / "session.jsonl"
    script = work.format(a="a" * 319, o="o" * 999, log=log)
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        *hf_args(hyperfine, "transcript"),
        f"sh -c {shlex.quote(script)}",
        "sh -c :",
    ]


def test_harness_hooks_tool_stat(tmp_path: Path) -> None:
    assert cases._HOOK.encode() == home.HOOK_SOURCE
    stat, hyperfine = harness_run(tmp_path, PARTS[1], False)
    assert stat == 3_000_000
    assert Path(f"{hyperfine}.stdout").read_text() == "0 0 94615dede97e756e\n"
    d = tmp_path / "run" / snapped(hyperfine).name
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        *["-N", "--runs", "200", "--input", str(d / "a.json")],
        "--export-json",
        str(tmp_path / "out/harness-hooks-hf.json"),
        f"python3 -I {d}/hook.py {d}/s.json",
    ]
    assert (snapped(hyperfine) / "s.json").read_bytes() == b"s" * 512


PRAGMAS = "PRAGMA busy_timeout = 30000; PRAGMA synchronous = FULL;"


@pytest.mark.skipif(shutil.which("sqlite3") is None, reason="sqlite3 is not on PATH")
def test_harness_db_tool_stat(tmp_path: Path) -> None:
    stat, hyperfine = harness_run(tmp_path, PARTS[2], False)
    assert stat == 2_000_000
    d = snapped(hyperfine)
    db = tmp_path / "run" / d.name / "turns.sqlite"
    commit = (
        f"{PRAGMAS} BEGIN IMMEDIATE; INSERT INTO turns VALUES (0, 0, randomblob(256)); "
        "INSERT INTO session VALUES (0, 1) ON CONFLICT(agent) DO UPDATE SET turns = "
        "turns + 1; COMMIT;"
    )
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        *hf_args(hyperfine, "db"),
        f"sqlite3 {db} '{commit}'",
        f"sqlite3 {db} '{PRAGMAS}'",
    ]
    # The held connection kept the write-ahead log, which the last connection's close
    # would have checkpointed and removed.
    assert sorted(p.name for p in d.iterdir()) == [
        "turns.sqlite",
        "turns.sqlite-shm",
        "turns.sqlite-wal",
    ]
    with closing(sqlite3.connect(d / "turns.sqlite")) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("SELECT * FROM session").fetchall() == [(0, 1)]
        turns = conn.execute("SELECT agent, turn, length(body) FROM turns")
        assert turns.fetchall() == [(0, 0, 256)]


def test_harness_state_tool_stat(tmp_path: Path) -> None:
    stat, hyperfine = harness_run(tmp_path, PARTS[3], False)
    assert stat == 2_000_000
    d = snapped(hyperfine)
    assert sorted(p.name for p in d.iterdir()) == ["new", "s"]
    assert (d / "s").read_bytes() == b"n" * 4096
    q = tmp_path / "run" / d.name
    assert Path(f"{hyperfine}.args").read_text().splitlines() == [
        *hf_args(hyperfine, "state"),
        f"sh -c 'cat {q}/s > /dev/null; cat {q}/new > {q}/s.tmp; mv {q}/s.tmp {q}/s'",
        (
            "sh -c 'cat --version > /dev/null; cat --version > /dev/null; "
            "mv --version > /dev/null'"
        ),
    ]


def test_flock_document_leaves_out_more_contenders() -> None:
    """The flock case's document names every param of its runs, so it does not
    cover a cell of the same params it sets that forks 8 processes per rank over
    4 counters."""
    case = CASES[K7]
    fixture = json.loads((ROOT / "tests/fixtures/xcheck/sqlite-xfs.json").read_text())
    world = {"world_size": 2, "num_nodes": 1}
    doc = XcheckDocument.model_validate(
        fixture
        | world
        | {"case": case.id, "scenario": case.scenario, "params": case.record_params()}
    )
    (row,) = build_summary([], xchecks={"x.json": doc}).xchecks
    params = {**case.params, "procs_per_rank": 8, "lock_files": 4}
    parsed = load_scenario(case.scenario).Params.model_validate(params)
    key = (case.scenario, doc.scenario_version, parsed.model_dump(mode="json"), 2, 1)
    assert xcheck_rows_for(*key, doc.fs_type, doc.source_digest, [row]) == []
    assert (row.params["procs_per_rank"], row.params["lock_files"]) == (1, 1)
