# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The cross-check cases: for each benchmark mode, the PRISM params, the independent
tool, the statistic each side yields, and the rule that judges them."""

import json
import os
import re
import shlex
import sqlite3
import statistics
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

from prism_bench.command import run_bounded
from prism_bench.crosscheck import Count
from prism_bench.errors import ScenarioError
from prism_bench.record import Property, RunRecord
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.agent import AgentSessionParams
from prism_bench.scenarios.agent_tools import (
    TOOLS,
    AgentToolsParams,
    CommandTable,
    HerdClass,
    build_hub,
)
from prism_bench.scenarios.reposhape import repo_shape
from prism_bench.scenarios.swarm_publish import AttemptPaths, PublishParams
from prism_bench.scenarios.workflow import build_tree, tree_sizes
from prism_bench.toolchain import child_env
from xcheck.parse import FioClat, fio_clat, hyperfine_times

RUN_TIMEOUT_S = 3600.0
"""The longest a PRISM or tool run of a case may take before it is killed, so a hung
mount ends the case instead of holding it."""


RATIO_TOLERANCE = Fraction(1, 10)
"""The provisional band of a ratio case, 0.9 to 1.1, as `prism selfcheck` uses."""


class RunFailed(Exception):
    """A PRISM or tool run that failed, which ends the case with exit 4."""


@dataclass(frozen=True)
class Ctx:
    """What a case's functions get: the filesystem under test, the out dir, which
    holds job files and outputs, the case's run dir under the target, removed after
    the case, the reference tool's path, and how `kit.py run` starts a tool."""

    target: Path
    out: Path
    run_dir: Path
    tool: str
    tool_prefix: Sequence[str]
    copies: int

    def run(self, argv: Sequence[str]) -> list[bytes]:
        """Run `argv` and return each process's stdout. Under `--tool-prefix
        local:<n>` it starts n copies at once, copy i with `XCHECK_ID=i`, and
        otherwise one process, after any other tool prefix. Raises RunFailed when a
        process cannot start, exits nonzero, or does not exit within
        RUN_TIMEOUT_S."""
        if self.copies:
            argvs = [["env", f"XCHECK_ID={i}", *argv] for i in range(self.copies)]
        else:
            argvs = [[*self.tool_prefix, *argv]]
        try:
            with ThreadPoolExecutor(len(argvs)) as pool:
                done = list(pool.map(lambda a: run_bounded(a, RUN_TIMEOUT_S), argvs))
        except OSError as err:
            raise RunFailed(f"{argvs[0][0]} could not start: {err.strerror}") from err
        command = shlex.join(argv)
        outs = []
        for d in done:
            if d is None:
                raise RunFailed(f"{command} did not exit in {RUN_TIMEOUT_S:g} s")
            if d.returncode != 0:
                lines = d.stderr.decode(errors="replace").strip().splitlines() or [""]
                raise RunFailed(f"{command} exited {d.returncode}: {lines[-1]}")
            outs.append(d.stdout)
        return outs


@dataclass(frozen=True)
class PrismRun:
    """One PRISM run as rank 0 printed its record, with each raw side file it wrote
    by name, such as `r0-steady` for rank 0's file of phase `steady`."""

    record: RunRecord
    raws: Mapping[str, Any]


@dataclass(frozen=True)
class Case:
    """What every case names: its id, `<scenario>/<mode>`, the scenario, the name
    and words of its statistic, the PRISM params of every run, the reference tool,
    the nodes its runs span, the `fs_type` values where its `--control` must fail,
    `("any",)` for every filesystem, `prepare`, which lays out what both sides
    need in the run dir and the out dir once, before any run, `min_ranks`, the
    fewest ranks each PRISM run must have, at least the fewest that the
    scenario's `world_error` accepts on the case's nodes, such as 2 for a case
    whose outcome needs contenders or whose scenario needs more ranks than its
    one board or evaluator, `exact_ranks`, true when each PRISM run must have
    exactly `min_ranks` ranks, since the work PRISM times matches the tool's only
    at `min_ranks`, and `tool_per_rank`, true when the tool starts one copy per
    rank, which a `--tool-prefix` such as `local:<n>` starts, and false when it
    runs as one process."""

    id: str
    scenario: str
    row: str
    statistic: str
    params: Mapping[str, Any]
    reference: str
    nodes: Literal[1, 2]
    control_beds: tuple[str, ...]
    prepare: Callable[[Ctx], None]
    min_ranks: int = field(default=1, kw_only=True)
    exact_ranks: bool = field(default=False, kw_only=True)
    tool_per_rank: bool = field(default=False, kw_only=True)

    def allows(self, ranks: int) -> bool:
        """Return whether `ranks`, the ranks of a PRISM run or the copies of a tool
        that starts one copy per rank, meet `min_ranks` and `exact_ranks`."""
        return ranks == self.min_ranks if self.exact_ranks else ranks >= self.min_ranks

    def record_params(self) -> dict[str, Any]:
        """Return every param of the case's runs in the form a record holds them,
        `params` parsed by the scenario's `Params` with the defaults of the rest,
        such as 4096 for `4KiB`, so a document covers only the records whose
        params all equal them."""
        parsed = load_scenario(self.scenario).Params.model_validate(self.params)
        dumped: dict[str, Any] = parsed.model_dump(mode="json")
        return dumped


@dataclass(frozen=True)
class RatioCase(Case):
    """A timing case: each side yields one time in ns per round, `tool_stat` runs
    the tool once, its control variant when its flag is set, and the rounds are
    judged by the ratio rule with the band `tolerance` around 1, `below_floor`
    under `floor_ns`."""

    kind: ClassVar[str] = "ratio"
    floor_ns: int | None
    prism_stat: Callable[[PrismRun], float]
    tool_stat: Callable[[Ctx, bool], float]
    tolerance: Fraction = RATIO_TOLERANCE


@dataclass(frozen=True)
class OutcomeCase(Case):
    """An outcome case: each run yields a count of outcomes in checks, and the
    pooled counts are judged by the overlap of their intervals, `inconclusive`
    below `min_trials` checks."""

    kind: ClassVar[str] = "outcome"
    min_trials: int
    prism_stat: Callable[[PrismRun], Count]
    tool_stat: Callable[[Ctx, bool], Count]


FLOOR_NS = 20_000
"""The floor of a timing case: a reference median below 20 us is `below_floor`. One
lstat on tmpfs, mostly each tool's own cost, takes about 1 us in PRISM and in fio,
as `agent.session/steady-lstat` shows there, so below 20 us that cost alone could
move the ratio by more than half the band."""

_HERD_AGENTS = 16
_HERD_OPS = 500


def _filestat_job(ctx: Ctx, name: str, stat_type: str, jobs: int, end: str) -> None:
    """Write the fio job `<name>.fio` into the out dir, whose `jobs` jobs each stat
    their own 1,000 files of 4 KiB in `d<job>` of the run dir by `stat_type` until
    the fio lines `end` stop it, and make those directories. `openfiles=1` closes
    each file before fio opens the next, and `filestat` stats a file when it opens
    it, so each 4 KiB file, one IO, is statted on every pass."""
    for j in range(jobs):
        (ctx.run_dir / f"d{j}").mkdir()
    (ctx.out / f"{name}.fio").write_text(
        f"""; written by tools/xcheck for case agent.session/{name}
[global]
ioengine=filestat
stat_type={stat_type}
directory={ctx.run_dir}
filename_format=d$jobnum/f$filenum
nrfiles=1000
filesize=4k
openfiles=1
numjobs={jobs}
{end}
group_reporting=1
[{name}]
"""
    )


def _fio_doc(ctx: Ctx, name: str) -> Any:
    [out] = ctx.run([ctx.tool, "--output-format=json+", str(ctx.out / f"{name}.fio")])
    return json.loads(out)


def _fio(ctx: Ctx, name: str) -> FioClat:
    return fio_clat(_fio_doc(ctx, name))


def _lstat_ns(run: PrismRun) -> float:
    """The mean time of one lstat of the steady lstat pass over every rank."""
    parts = [
        run.raws[f"r{r}-steady"]["step_part_ns"]["lstat_pass"]
        for r in range(run.record.ranks.world_size)
    ]
    return float(sum(p["ns"] for p in parts) / sum(p["ops"] for p in parts))


def _p50_ns(run: PrismRun, phase: str) -> float:
    latency = {p.name: p.latency for p in run.record.phases}[phase]
    # A phase with no op has no median, which the kit reports as a sample of 0.
    return float(latency.p50_ns or 0)


def _stat_herd_ns(ctx: Ctx, control: bool) -> float:
    """The median stat time of fio's herd, which must have done every stat, or
    raises ValueError."""
    clat = _fio(ctx, "probe-stat-herd")
    want = _HERD_AGENTS * _HERD_OPS
    if clat.n != want:
        raise ValueError(f"fio did {clat.n} stats, expected {want}")
    return clat.p50_ns


_GREP: dict[str, Any] = {
    "agents_per_rank": 1,
    "probes": ["grep"],
    "probe_ops": 3,
    "duration_s": 2,
}


def _grep_tree(ctx: Ctx) -> None:
    """Build in `src` of the run dir the seeded tree that `agent.session` builds for
    `_GREP`, so the tool reads the bytes and layout each agent's workspace copies."""
    p = AgentSessionParams.model_validate(_GREP)
    sizes = tree_sizes(p.num_files, p.total_bytes, p.size_distribution, p.seed)
    build_tree(str(ctx.run_dir / "src"), sizes, p.files_per_dir, p.seed)


def _net_ns(ctx: Ctx, name: str, runs: int, work: list[str], start: list[str]) -> float:
    """The median time of `runs` hyperfine runs of `work`, after 1 warm-up run, less
    the median of as many runs of `start`, which starts the same processes but does
    almost none of the work, so their start is not in the sample. hyperfine writes
    its JSON to `<name>-hf.json` in the out dir."""
    out = ctx.out / f"{name}-hf.json"
    ctx.run(
        [ctx.tool, "-N", "--runs", str(runs), "--warmup", "1", "--export-json"]
        + [str(out), shlex.join(work), shlex.join(start)]
    )
    works, starts = hyperfine_times(json.loads(out.read_text()))
    return round((statistics.median(works) - statistics.median(starts)) * 1e9)


def _grep_ns(ctx: Ctx, control: bool) -> float:
    """The net time of 3 hyperfine runs of `find` with one `cat` per batch of files
    over the tree, one `cat` per file for the control, beside a `find` that walks
    nothing and starts one `cat`."""
    src = str(ctx.run_dir / "src")
    end = ";" if control else "+"
    read = ["find", src, "-type", "f", "-exec", "cat", "--", "{}", end]
    start = ["find", src, "-maxdepth", "0", "-exec", "cat", "--", "/dev/null", ";"]
    return _net_ns(ctx, "probe-grep", 3, read, start)


_SCRIPTS = Path(__file__).resolve().parent
_ROW_SIZE = 256
_RECORD_SIZE = 512
# swarm.sqlite's schema, restated so the tool side does not make its database
# with PRISM's code.
_SCHEMA = """
CREATE TABLE counter(id INTEGER PRIMARY KEY, n INTEGER);
INSERT INTO counter VALUES (0, 0);
CREATE TABLE rows(rank INTEGER, i INTEGER, body BLOB);
"""


def _script(ctx: Ctx, name: str, *args: object) -> list[dict[str, Any]]:
    """Run the work script `name` with `args` and return the JSON line each of its
    processes printed. The tool's directory leads PATH, so the script runs the tool
    that the document names."""
    path = f"{Path(ctx.tool).parent}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
    argv = ["env", f"PATH={path}", "bash", str(_SCRIPTS / name), *map(str, args)]
    return [json.loads(line) for out in ctx.run(argv) for line in out.splitlines()]


def _semantics_count(run: PrismRun, prop: Property) -> Count:
    """The violations in checks of PRISM's check of the property `prop`."""
    check = {c.property: c for c in run.record.semantics}[prop]
    return Count(check.violations, check.checked)


def _mean_ns(run: PrismRun, phase: str) -> float:
    """The mean time of one op of `phase`."""
    mean_ns = {p.name: p.latency for p in run.record.phases}[phase].mean_ns
    assert mean_ns is not None  # an ok run timed each op of its phases
    return mean_ns


def _txn_ns(ctx: Ctx, txns: int, journal: str, *flags: object) -> float:
    """The mean time of one of `txns` sqlite3 CLI transactions to a new database
    with `journal`, less the time of a CLI that only sets the pragmas, with the
    further `flags` of `sqlite_txn.sh`."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        args = (f"{d}/txn.db", txns, _ROW_SIZE, journal, "full", *flags)
        [doc] = _script(ctx, "sqlite_txn.sh", "txns", *args)
    return float((doc["wall_ns"] - doc["baseline_ns"]) / doc["txns"])


_SESSIONS = 8


def _sessions_ns(ctx: Ctx, control: bool) -> float:
    """The mean of the mean transaction times of `_SESSIONS` sqlite3 CLI streams run
    at once, 500 transactions each to its own WAL database, or under the control a
    rollback journal. Each commits as many, so this is the mean over every
    transaction, as PRISM's phase mean is."""
    journal = "delete" if control else "wal"
    with ThreadPoolExecutor(_SESSIONS) as pool:
        return statistics.fmean(
            pool.map(lambda _: _txn_ns(ctx, 500, journal), range(_SESSIONS))
        )


def _census(db: Path, txns: Mapping[int, int]) -> Count:
    """Count the faults of the shared database `db` after each writer w committed
    `txns[w]` transactions, by the rule of PRISM's `fcntl_exclusion` check of
    `swarm.sqlite`: an integrity text other than `ok` is one, a counter row that is
    missing or holds NULL one, each increment the counter lacks or has beyond the
    transactions one, each row `(w, i)` that a transaction did not write or that
    repeats one, and each written row that is missing. The rows' bodies are random,
    so a wrong body is not counted. Raises ValueError when SQLite cannot read
    `db`."""
    try:
        with closing(sqlite3.connect(db)) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            got = conn.execute("SELECT CAST(n AS INTEGER) FROM counter WHERE id = 0")
            first = got.fetchone()
            rows = Counter(conn.execute("SELECT rank, i FROM rows"))
    except sqlite3.DatabaseError as err:
        raise ValueError(f"census of {db}: {err}") from err
    total = sum(txns.values())
    want = {(w, i) for w, n in txns.items() for i in range(n)}
    counter = None if first is None else first[0]
    faults = (integrity != "ok") + (1 if counter is None else abs(counter - total))
    faults += sum(n - (row in want) for row, n in rows.items())
    faults += len(want - rows.keys())
    return Count(faults, total)


def _shared_faults(ctx: Ctx, control: bool) -> Count:
    """Count the faults of one database that every copy of the sqlite3 stream
    commits 500 transactions to."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        db = Path(d, "shared.db")
        # Made before the writers start, since two that each find no database
        # would both create its tables.
        with closing(sqlite3.connect(db)) as conn:
            conn.executescript(_SCHEMA)
        args = (db, 500, _ROW_SIZE, "delete", "full", "--writer", "env")
        docs = _script(ctx, "sqlite_txn.sh", "txns", *args)
        return _census(db, {doc["writer"]: doc["txns"] for doc in docs})


def _prism_lost(run: PrismRun) -> Count:
    """The appended records of phase `append` that no intact chunk holds."""
    hazards = {p.name: p.hazards for p in run.record.phases}["append"]
    if hazards is None or hazards.append is None:
        raise ValueError("phase append has no append outcome")
    return Count(hazards.append.lost, hazards.append.appended)


def _lost_records(log: bytes, records: Mapping[int, int], size: int) -> int:
    """Count the records `0` to `records[w] - 1` of each writer w that no `size`-byte
    chunk of `log` holds whole, as PRISM's `lost` counts them."""
    whole = re.compile(rb"W(\d{5}):(\d{8}):x{%d}\n" % (size - 17))
    held = set()
    for start in range(0, len(log), size):
        if m := whole.fullmatch(log, start, start + size):
            held.add((int(m[1]), int(m[2])))
    return sum((w, s) not in held for w, n in records.items() for s in range(n))


def _appends_lost(ctx: Ctx, control: bool) -> Count:
    """Count the records lost from one log that every copy of `append_race.sh`
    appends 10,000 records to, or overwrites under the control."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        log = Path(d, "log")
        flags = ["--mode", "overwrite"] if control else []
        args = (log, "env", 10_000, _RECORD_SIZE, *flags)
        docs = _script(ctx, "append_race.sh", "write", *args)
        records = {doc["id"]: doc["records"] for doc in docs}
        lost = _lost_records(log.read_bytes(), records, _RECORD_SIZE)
    return Count(lost, sum(records.values()))


_LOCK_CONTENDERS = 2
"""The fewest writers of `coord.lock/flock` on each side, since one writer alone
loses no update with or without the lock."""


def _lock_violations(ctx: Ctx, control: bool) -> Count:
    """Count the violations of the lock in the increments of one counter that every
    copy of `flock_count.sh` makes 2,000 times, by the rule of PRISM's
    `flock_exclusion` check of `coord.lock`: each update missing from the counter
    one, each increment that found the owner slot holding a value one, and the
    slot one when it still holds a value. Under the control each copy writes the
    counter after it releases the lock. Raises RunFailed when fewer than
    `_LOCK_CONTENDERS` copies ran."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        Path(d, "counter").write_text("0\n")
        Path(d, "owner").write_text("")
        flags = ["--mode", "early"] if control else []
        docs = _script(ctx, "flock_count.sh", "inc", d, 2000, *flags)
        counter = int(Path(d, "counter").read_text())
        marked = Path(d, "owner").read_text() != ""
    if len(docs) < _LOCK_CONTENDERS:
        raise RunFailed(
            f"the case needs {_LOCK_CONTENDERS} copies of flock_count.sh, and "
            f"{len(docs)} ran; give --tool-prefix local:{_LOCK_CONTENDERS}"
        )
    ops = sum(doc["ops"] for doc in docs)
    overlaps = sum(doc["overlaps"] for doc in docs)
    return Count(abs(ops - counter) + overlaps + marked, ops)


_SYNC_BEDS = ("ext4", "xfs", "btrfs", "nfs", "nfs4", "lustre")
"""The filesystems where a sync costs time, so a control that syncs more or less
often than its case fails there."""
_APPENDS = 200
_APPEND_SIZE = 4096


def _append_ns(ctx: Ctx, flush: str, control: bool) -> float:
    """Write the fio job `held-writer-<flush>.fio` into the out dir and run it, and
    return the mean time of one write with its share of the syncs, which fio times
    apart from the writes. The job appends `_APPENDS` writes of `_APPEND_SIZE` bytes
    to a new file in the run dir with `flush` after each, or after every fourth
    under the control. `file_append=1` writes at the end of the file, as O_APPEND
    does for its one writer, and `fallocate=none` keeps fio from allocating the
    file first, which would make the writes overwrites."""
    name = f"held-writer-{flush}"
    every = 4 if control else 1
    line = "" if flush == "none" else f"{flush}={every}\n"
    (ctx.out / f"{name}.fio").write_text(
        f"""; written by tools/xcheck for case swarm.board/{name}
[global]
ioengine=psync
rw=write
file_append=1
fallocate=none
bs={_APPEND_SIZE}
size={_APPENDS * _APPEND_SIZE}
{line}filename={ctx.run_dir}/append
unlink=1
[{name}]
"""
    )
    [job] = _fio_doc(ctx, name)["jobs"]
    write, syncs = job["write"], job["sync"]
    share = syncs["lat_ns"]["mean"] * syncs["total_ios"] / write["total_ios"]
    return float(write["clat_ns"]["mean"] + share)


def _held_writer(flush: str) -> RatioCase:
    """The case of `swarm.board` under `writer_fd=held` with `flush`."""
    return RatioCase(
        id=f"swarm.board/held-writer-{flush}",
        scenario="swarm.board",
        row="append",
        statistic=(
            f"mean time of one append of one 4 KiB generation, with flush={flush}, "
            "through the board fd one writer holds open with O_APPEND, 200 back to "
            "back; fio's psync job makes 200 appends of 4 KiB to a new file with "
            "the same flush, timed as one write plus its share of the syncs"
        ),
        params={
            "publish": "append",
            "writer_fd": "held",
            "flush": flush,
            "post_size": _APPEND_SIZE,
            "posts_per_flush": 1,
            "flushes": _APPENDS,
            "duration_s": None,
            "placement": "same_node",
        },
        reference="fio",
        nodes=1,
        # A flush after every fourth append costs a quarter of a sync per append.
        # A control with no flush would append in a few us, below the floor.
        control_beds=() if flush == "none" else _SYNC_BEDS,
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _mean_ns(run, "append"),
        tool_stat=lambda ctx, control: _append_ns(ctx, flush, control),
        min_ranks=2,
    )


# One reader follows each tool run, so 100 generations let the two tool runs of the
# case pool the 200 checks that PRISM's 4 judged readers make in one run.
_TAIL_GENERATIONS = 100


def _tail_missed(ctx: Ctx, control: bool) -> Count:
    """Count the generations that the readers of `tail_follow.sh` did not see whole,
    in the generations each followed. Rank 0 of the tool prefix appends
    `_TAIL_GENERATIONS` generations of 16 posts of 1 KiB to a new log with no
    flush, one every 0.1 s, and every other rank follows the log with tail -F
    until it sees every generation or 130 s pass, about 120 s past the last
    generation."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        args = (Path(d, "board"), _TAIL_GENERATIONS, 16, 1024, 0.1, 130)
        docs = _script(ctx, "tail_follow.sh", "env", *args)
    readers = [doc for doc in docs if doc["role"] == "reader"]
    return Count(
        sum(r["missed"] for r in readers), sum(r["generations"] for r in readers)
    )


_FORUM_GENERATIONS = 60
_FORUM_POSTS = 4
_FORUM_POST_SIZE = 1024
_FORUM_INTERVAL_MS = 50


def _copied_bad(ctx: Ctx, change: str) -> Count:
    """Count the reads of `copy_board.sh` that held no whole generation or an older
    one than a read before, in the reads and the readers that never read the last
    generation, as PRISM counts a reader's timeout as a check and not a violation.
    Rank 0 of the tool prefix copies `_FORUM_GENERATIONS` generations of
    `_FORUM_POSTS` posts, or more under `shrink`, over a new board with cp, one every
    `_FORUM_INTERVAL_MS` ms, and every other rank rereads the board whole with dd for
    up to 90 s."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        board = Path(d, "board")
        args = (_FORUM_GENERATIONS, _FORUM_POSTS, _FORUM_POST_SIZE, change)
        interval_s = f"{_FORUM_INTERVAL_MS / 1000:g}"
        docs = _script(ctx, "copy_board.sh", board, *args, interval_s, 90)
    readers = [doc for doc in docs if doc["role"] == "reader"]
    return Count(
        sum(r["torn"] + r["older"] for r in readers),
        sum(r["reads"] + r["timed_out"] for r in readers),
    )


def _forum(change: str) -> OutcomeCase:
    """The case of `swarm.board` copying each generation over the board under
    `change`, read whole by readers on the same node."""
    return OutcomeCase(
        id=f"swarm.board/forum-{change.replace('_', '-')}",
        scenario="swarm.board",
        row="torn",
        statistic=(
            "share of whole reads of the board that held no whole generation or an "
            "older one, among those reads and the readers that timed out, while one "
            f"writer copies 60 generations under change={change} "
            "over it, one every 50 ms, each by O_TRUNC and sendfile from a temporary "
            "file; copy_board.sh copies as many such generations over a board with "
            "cp, which opens it with O_TRUNC, while readers on the same node reread "
            "it whole with dd"
        ),
        params={
            "publish": "copyfile",
            "change": change,
            "check": "digest",
            "post_size": _FORUM_POST_SIZE,
            "posts_per_flush": _FORUM_POSTS,
            "flushes": _FORUM_GENERATIONS,
            "flush_interval_ms": _FORUM_INTERVAL_MS,
            "duration_s": None,
            "placement": "same_node",
        },
        reference="cp",
        nodes=1,
        control_beds=(),
        prepare=lambda ctx: None,
        min_trials=1000,
        prism_stat=lambda run: _semantics_count(run, "inplace_atomic"),
        tool_stat=lambda ctx, control: _copied_bad(ctx, change),
        min_ranks=2,
        tool_per_rank=True,
    )


_RECORDS = 2000
_EVENTLOG: dict[str, Any] = {
    "consumers": 0,
    "record_sigma": 0,
    "record_median": "4KiB",
    "records_per_s": 0,
    "duration_s": None,
}
_APPEND = _EVENTLOG | {"records_per_writer": _RECORDS, "segment_bytes": "1GiB"}
# A line as long as a seal line of swarm.eventlog, 53 bytes with its newline. Only
# its length matters, so the control's 8 MiB seal appends it unchanged.
_SEAL_LINE = "S 000000 0000000000 0000000000 00001024 000004194304"


def _record_ns(run: PrismRun) -> float:
    """The mean time of one append of phase `append` with its share of the flushes
    of phase `sync`, which runs only when `flush_every` is above 1."""
    latency = {p.name: p.latency for p in run.record.phases}
    spent = 0.0
    for name in ("append", "sync"):
        if name in latency:
            mean_ns = latency[name].mean_ns
            assert mean_ns is not None  # an ok run timed each of its ops
            spent += mean_ns * latency[name].n
    return spent / latency["append"].n


def _fio_append(ctx: Ctx, name: str, flush: str) -> dict[str, Any]:
    """Write the fio job `<name>.fio` into the out dir, which appends 2,000 writes
    of 4 KiB by psync to a new file in the run dir, with the sync option `flush`,
    such as `fsync=16`, or none when it is empty, run it, and return fio's json+
    document. fio creates the file at its open and does not preallocate it, so
    each write extends it, as each append of PRISM's does, and it writes one buffer
    unchanged, as PRISM writes from its pool, since scrambling each buffer adds
    time to a 4 KiB write."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        job = ctx.out / f"{name}.fio"
        job.write_text(
            f"""; written by tools/xcheck for case swarm.eventlog/{name}
[global]
ioengine=psync
rw=write
bs=4k
size={_RECORDS * 4}k
create_on_open=1
fallocate=none
scramble_buffers=0
filename={d}/log
{flush}
[append]
"""
        )
        [out] = ctx.run([ctx.tool, "--output-format=json+", str(job)])
    doc: dict[str, Any] = json.loads(out)
    return doc


def _fio_record_ns(ctx: Ctx, name: str, flush: str) -> float:
    """The mean time of one write of fio's append job with its share of the job's
    syncs, since means add where medians do not."""
    [job] = _fio_append(ctx, name, flush)["jobs"]
    write, sync = job["write"], job["sync"]
    syncs = sync["lat_ns"]["mean"] * sync["total_ios"] / write["total_ios"]
    return float(write["clat_ns"]["mean"] + syncs)


def _seal_ns(ctx: Ctx, control: bool) -> float:
    """The lower median time, the 5th smallest, of 10 hyperfine runs of sh sealing
    a segment that `head` wrote and left unsynced, as appends leave one, less the
    lower median of 10 runs that start `sync` and `mv` with `--version`, so their
    start is not in the sample: `sync` fsyncs the segment, `mv` renames it, `printf`
    appends one line to the manifest, and `:` creates the next segment. The lower
    median matches PRISM's nearest-rank p50 of its 10 seals. The segment is 4 MiB,
    and 8 MiB under the control. Only the seal runs have `head` as their prepare, so
    no start run overlaps the writeback of a segment. `$$`, the PID of each run's
    shell, gives each run new names, as each seal of PRISM's makes."""
    size = (8 if control else 4) << 20
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        q = shlex.quote(d)
        seal = [
            f"sync {q}/seg.open",
            f"mv {q}/seg.open {q}/seg.$$",
            f"printf '%s\\n' {shlex.quote(_SEAL_LINE)} >> {q}/manifest",
            f": > {q}/next.$$",
        ]
        start = "sync --version > /dev/null && mv --version > /dev/null"
        out = ctx.out / "seal-hf.json"
        ctx.run(
            [ctx.tool, "--shell", "sh", "--runs", "10", "--export-json", str(out)]
            + ["--prepare", f"head -c {size} /dev/urandom > {q}/seg.open"]
            + ["--prepare", ":", " && ".join(seal), start]
        )
    seals, starts = hyperfine_times(json.loads(out.read_text()))
    return round((statistics.median_low(seals) - statistics.median_low(starts)) * 1e9)


_POLL_ROUNDS = 100
_POLL_START_S = 10
"""Seconds from the start of `visibility_poll.sh` to its first change, time for the
changer to make its files and for the processes on both nodes to start."""


def _polled(ctx: Ctx, event: str, pattern: str, timeout_s: float) -> list[Any]:
    """Run `visibility_poll.sh` for `_POLL_ROUNDS` rounds of `event` in a new dir of
    the run dir, one change every `timeout_s` + 2 s, and return the pollers'
    documents. Raises ValueError when a process began a round late, which would
    leave the poller's first try before the change."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        start = int(time.time()) + _POLL_START_S
        args = (d, _POLL_ROUNDS, event, pattern, start, timeout_s + 2, timeout_s)
        docs = _script(ctx, "visibility_poll.sh", *args)
    if late := sum(doc["late"] for doc in docs):
        raise ValueError(f"visibility_poll.sh began {late} rounds late")
    return [doc for doc in docs if doc["role"] == "poller"]


def _stale_first(run: PrismRun) -> Count:
    """The polls of phase `visibility` whose first try missed the change."""
    hazards = {p.name: p.hazards for p in run.record.phases}["visibility"]
    if hazards is None or hazards.stale_read is None:
        raise ValueError("phase visibility has no stale_read outcome")
    return Count(hazards.stale_read.first_try_stale, hazards.stale_read.polls)


def _stat_event(event: str, change: str) -> OutcomeCase:
    """The case of `coord.visibility` polling by stat for `change`, the work of
    `event`, from the other node."""

    def tool_stat(ctx: Ctx, control: bool) -> Count:
        docs = _polled(ctx, event, "stat", 2)
        return Count(
            sum(d["first_try_stale"] for d in docs), sum(d["rounds"] for d in docs)
        )

    return OutcomeCase(
        id=f"coord.visibility/events-{event}-stat",
        scenario="coord.visibility",
        row="stale",
        statistic=(
            f"share of stat polls whose first try, right after the change, missed "
            f"{change} that a rank on the other node made, 100 rounds of one pair; "
            "visibility_poll.sh makes the same change every 4 s and stats it from "
            "the other node with bash builtins, its first try 0.5 s after the change"
        ),
        params={
            "event": event,
            "poll": "stat",
            "rounds": _POLL_ROUNDS,
            "duration_s": None,
            "timeout_s": 2,
        },
        reference="bash",
        nodes=2,
        control_beds=(),
        prepare=lambda ctx: None,
        min_trials=200,
        prism_stat=_stale_first,
        tool_stat=tool_stat,
        min_ranks=2,
        tool_per_rank=True,
    )


def _nested_missed(ctx: Ctx, control: bool) -> Count:
    """Count the rounds in which `visibility_poll.sh`, gating each look on the
    directory's mtime, never saw a file created in its subdirectory. The control
    stats the file on every try instead."""
    docs = _polled(ctx, "nested_create", "stat" if control else "dirmtime", 0.5)
    return Count(sum(d["missed"] for d in docs), sum(d["rounds"] for d in docs))


def _tools_repo(ctx: Ctx, params: Mapping[str, Any]) -> None:
    """Build in the run dir the bare repo `hub.git` that `agent.tools` builds for
    `params`, whose clones are the reference's workspaces, and `home`, the empty
    home of the reference's children."""
    p = AgentToolsParams.model_validate(params)
    shape = repo_shape(p.tree_profile, p.seed, "text")
    try:
        build_hub(str(ctx.run_dir / "src"), str(ctx.run_dir / "hub.git"), shape)
    except ScenarioError as err:
        raise RunFailed(str(err)) from err
    (ctx.run_dir / "home").mkdir()


def _tools_lines(params: Mapping[str, Any], cls: HerdClass, control: bool) -> list[str]:
    """The script of each call of phase `op-<cls>` of `agent.tools` at `params`, in
    call order, as an agent gives it to `/bin/sh -c`, or under the control the
    script run twice."""
    p = AgentToolsParams.model_validate(params)
    table = CommandTable(p, repo_shape(p.tree_profile, p.seed, "text"))
    lines = [table.calls[k].command for k in table.herd(cls)]
    return [f"{line}; {line}" for line in lines] if control else lines


def _tools_env(ctx: Ctx, params: Mapping[str, Any]) -> list[str]:
    """The `NAME=VALUE` words of the environment `agent.tools` gives its children,
    the caller's PATH among them, with the run dir's `home`."""
    path = os.environ.get("PATH", os.defpath)
    seed = AgentToolsParams.model_validate(params).seed
    env = child_env(path=path, home=str(ctx.run_dir / "home"), seed=seed)
    return [f"{k}={v}" for k, v in env.items()]


def _clone(ctx: Ctx, params: Mapping[str, Any], root: str, n: int) -> None:
    """Clone `hub.git` into `<root>/<i>` for each i below n, as each agent's startup
    op clones its workspace."""
    hub = str(ctx.run_dir / "hub.git")
    for i in range(n):
        ctx.run(
            ["env", "-i", *_tools_env(ctx, params), TOOLS["git"]]
            + ["-c", "core.hooksPath=/dev/null", "clone", "--quiet", "--no-hardlinks"]
            + [hub, f"{root}/{i}"]
        )


def _tools_call_ns(
    ctx: Ctx, params: Mapping[str, Any], cls: HerdClass, control: bool
) -> float:
    """The median over the case's command lines of the median of 3 hyperfine runs of
    `/bin/sh -c` with each, after 1 warm-up run, with its output read through a
    pipe, in a fresh clone, less the median of 3 runs of `true`."""
    hf = ctx.out / f"tools-{cls}-hf.json"
    shells = [
        shlex.join([TOOLS["sh"], "-c", line])
        for line in _tools_lines(params, cls, control)
    ]
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        _clone(ctx, params, d, 1)
        ctx.run(
            ["env", "-i", "-C", f"{d}/0", *_tools_env(ctx, params), ctx.tool, "-N"]
            + ["--runs", "3", "--warmup", "1", "--output=pipe"]
            + ["--export-json", str(hf), *shells, TOOLS["true"]]
        )
    *calls, true = hyperfine_times(json.loads(hf.read_text()))
    call_s = statistics.median(statistics.median(times) for times in calls)
    return round((call_s - statistics.median(true)) * 1e9)


def _tools_makespan_ns(
    ctx: Ctx, params: Mapping[str, Any], cls: HerdClass, n: int, control: bool
) -> float:
    """The median makespan of one `herd.sh` run per command line of the case, in
    order, each releasing n copies of `/bin/sh -c` with the line through xargs -P,
    copy i in fresh clone i, with its output read through a pipe. Each run's
    RUNDIR is node-local, under $TMPDIR."""
    makespans: list[int] = []
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        _clone(ctx, params, d, n)
        for line in _tools_lines(params, cls, control):
            with tempfile.TemporaryDirectory() as rundir:
                [out] = ctx.run(
                    ["env", "-i", *_tools_env(ctx, params), f"HERD_CWD_ROOT={d}"]
                    + ["bash", str(_SCRIPTS / "herd.sh"), "xargs", str(n), rundir]
                    + ["--", TOOLS["sh"], "-c", line]
                )
            makespans.append(json.loads(out)["makespan_ns"])
    return statistics.median(makespans)


_TOOLS_CALLS = 5
_TOOLS_BURSTS = 3
_TOOLS_HERD_CLASSES: tuple[HerdClass, ...] = ("view", "search", "test", "git")


def _tools_call(cls: HerdClass) -> RatioCase:
    """The case of one warm `agent.tools` call of class `cls`."""
    params = {
        "agents_per_rank": 1,
        "iterations": 0,
        "herd_classes": [cls],
        "herd_ops": _TOOLS_CALLS,
        "herd_warmup": 1,
        "spawn_control": True,
    }
    return RatioCase(
        id=f"agent.tools/{cls}-warm",
        scenario="agent.tools",
        row=f"{cls}-warm",
        statistic=(
            f"median time of one {cls} call of one agent, 5 planned command lines "
            "after one warm-up round, less the median spawn of true; hyperfine "
            "runs /bin/sh -c with each line in a fresh clone of the same repository "
            "3 times after 1 warm-up, its output read through a pipe, less the "
            "median of 3 runs of true"
        ),
        params=params,
        reference="hyperfine",
        nodes=1,
        control_beds=("any",),
        prepare=lambda ctx: _tools_repo(ctx, params),
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, f"op-{cls}") - _p50_ns(run, "spawn"),
        tool_stat=lambda ctx, control: _tools_call_ns(ctx, params, cls, control),
        exact_ranks=True,
    )


def _tools_herd(cls: HerdClass, n: int) -> RatioCase:
    """The case of `n` `agent.tools` agents released at once on calls of class
    `cls`."""
    # No warm-up on either side: both run their bursts on fresh clones.
    params = {
        "agents_per_rank": n,
        "iterations": 0,
        "herd_classes": [cls],
        "herd_ops": _TOOLS_BURSTS,
        "herd_gap_ms": 2000,
    }
    return RatioCase(
        id=f"agent.tools/{cls}-herd{n}",
        scenario="agent.tools",
        row=f"{cls}-herd{n}",
        statistic=(
            f"median makespan of 3 planned {cls} command lines, each run by {n} "
            "agents released at once, each in its own workspace; herd.sh releases "
            f"{n} copies of /bin/sh -c with each line through xargs -P, each in its "
            "own fresh clone of the same repository, its output read through a pipe"
        ),
        params=params,
        reference="xargs",
        nodes=1,
        control_beds=("any",),
        prepare=lambda ctx: _tools_repo(ctx, params),
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: statistics.median(run.raws[f"r0-op-{cls}"]["burst_ns"]),
        tool_stat=lambda ctx, control: _tools_makespan_ns(ctx, params, cls, n, control),
        exact_ranks=True,
    )


_PUBLISHERS = (0, 1)
_HISTORY: dict[str, Any] = {
    "layout": "wide",
    "history_attempts": 62,
    "attempts": 2,
    "browses": 12,
    "evaluators": 1,
    "num_files": 4,
    "total_bytes": "16KiB",
    "placement": "same_node",
    "cache": "as-is",
    "duration_s": None,
}
_HISTORY_RANKS = len(_PUBLISHERS) + _HISTORY["evaluators"]


def _store(ctx: Ctx, key_dirs: int) -> None:
    """Make in `attempts` of the run dir an empty directory under each name that a
    `browse` walk of `_HISTORY` with `key_dirs` lists: the 62 past attempts and 2
    attempts of publishers 0 and 1 on `_HISTORY_RANKS` ranks with 1 evaluator."""
    paths = AttemptPaths(str(ctx.run_dir / "attempts"), "wide", key_dirs, _PUBLISHERS)
    for p in _PUBLISHERS:
        for m in range(_HISTORY["history_attempts"]):
            Path(paths.entry(p, m, f"h{m}")).mkdir(parents=True)
        for n in range(_HISTORY["attempts"]):
            Path(paths.attempt(p, n)).mkdir()


def _walk_ns(ctx: Ctx, name: str, depth: int, control: bool) -> float:
    """The net time of 3 hyperfine runs of `find` listing the store and lstating
    each entry down to `depth`, beside a `find` that lstats only the store, with
    hyperfine's JSON named by `name`. The control has no depth limit, so it also
    lists every attempt."""
    attempts = str(ctx.run_dir / "attempts")
    limit = [] if control else ["-mindepth", "1", "-maxdepth", str(depth)]
    walk = ["find", attempts, *limit, "-printf", "%s\\n"]
    start = ["find", attempts, "-maxdepth", "0", "-printf", "%s\\n"]
    return _net_ns(ctx, name, 3, walk, start)


def _history(mode: str, key_dirs: int) -> RatioCase:
    """The case `swarm.publish/<mode>` browsing one directory of past attempts,
    spread over `key_dirs` directories in it."""
    if key_dirs == 1:
        depth, spread = 1, "in one directory"
    else:
        depth, spread = 2, f"spread over {key_dirs} directories in one"
    return RatioCase(
        id=f"swarm.publish/{mode}",
        scenario="swarm.publish",
        row="browse",
        statistic=(
            "median time of one browse walk, which lists the attempts directories "
            "and stats every entry, over the 128 attempts and past attempts of 2 "
            f"publishers {spread}; find lists and lstats a store of the same "
            "names, less the start of a find that lstats only the store"
        ),
        params=_HISTORY | {"key_dirs": key_dirs},
        reference="hyperfine",
        nodes=1,
        control_beds=("any",),
        prepare=lambda ctx: _store(ctx, key_dirs),
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, "browse"),
        tool_stat=lambda ctx, control: _walk_ns(ctx, mode, depth, control),
        min_ranks=_HISTORY_RANKS,
        exact_ranks=True,
    )


def _attempt(root: Path, params: Mapping[str, Any]) -> None:
    """Build at `root` an attempt of `swarm.publish` at `params`: the seeded tree
    that each attempt copies, and `MANIFEST`, its receipt, one line of path, size,
    and blake2b digest per file."""
    p = PublishParams.model_validate(params)
    sizes = tree_sizes(p.num_files, p.total_bytes, p.size_distribution, p.seed)
    build_tree(str(root), sizes, p.files_per_dir, p.seed)
    files = json.loads(Path(f"{root}.manifest.json").read_text())["files"]
    receipt = "".join(f"{f['path']} {f['size']} {f['blake2b']}\n" for f in files)
    (root / "MANIFEST").write_text(receipt)


_REAP: dict[str, Any] = {
    "reap": True,
    "reap_holder": "same_node",
    "attempts": 8,
    "num_files": 10,
    "total_bytes": "40KiB",
    "placement": "same_node",
    "cache": "as-is",
    "duration_s": None,
}


def _enotempty(run: PrismRun) -> Count:
    """The removals of phase `reap` that met ENOTEMPTY or EBUSY, in removals: those
    and the phase's ops, the removals that completed."""
    reap = {p.name: p for p in run.record.phases}["reap"]
    if reap.hazards is None or reap.hazards.leftovers is None:
        raise ValueError("phase reap has no leftovers")
    stuck = reap.hazards.leftovers.enotempty
    return Count(stuck, reap.ops + stuck)


def _reap_failed(ctx: Ctx, control: bool) -> Count:
    """Count the removals of `reap_holder.sh` that failed, of 8 copies of the attempt
    in `src`, each removed while the script holds its `MANIFEST` open, or after it
    closed it under the control."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        flags = ["--mode", "release"] if control else []
        [doc] = _script(ctx, "reap_holder.sh", ctx.run_dir / "src", d, 8, *flags)
    return Count(doc["failed"], doc["removes"])


_BLOB: dict[str, Any] = {
    "payload": "blob",
    "num_files": 1,
    "total_bytes": "256MiB",
    "attempts": 1,
    "evaluators": 1,
    "placement": "same_node",
    "cache": "as-is",
    "duration_s": None,
}


def _blob(ctx: Ctx) -> None:
    """Lay out in `p0` of the run dir what one refresh of `_BLOB` reads: `CURRENT`,
    which names `p0/a0`, and that attempt."""
    _attempt(ctx.run_dir / "p0/a0", _BLOB)
    (ctx.run_dir / "p0/CURRENT").write_text("p0/a0\n")


def _refresh_ns(ctx: Ctx, control: bool) -> float:
    """The net time of 5 hyperfine runs of sh reading `CURRENT`, the attempt's
    `MANIFEST`, and its one file with cat, cat, and dd, beside a sh that starts the
    same three on /dev/null. The control's dd reads only the first 1 MiB."""
    p = shlex.quote(str(ctx.run_dir / "p0"))
    count = " count=1" if control else ""
    read = (
        f"cat {p}/CURRENT > /dev/null; cat {p}/a0/MANIFEST > /dev/null; "
        f"dd if={p}/a0/d0000/f00000000 of=/dev/null bs=1M status=none{count}"
    )
    start = (
        "cat /dev/null > /dev/null; cat /dev/null > /dev/null; "
        "dd if=/dev/null of=/dev/null bs=1M status=none"
    )
    return _net_ns(ctx, "blob-refresh", 5, ["sh", "-c", read], ["sh", "-c", start])


_PART_TOLERANCE = Fraction(1, 5)
"""The band of a harness part, 0.8 to 1.2: a part is a few file calls or one
process, so the client's noise and each tool's own cost move its ratio more than a
whole op's."""
_TURNS = 200
_HARNESS: dict[str, Any] = {
    "harness": "home",
    "agents_per_rank": 1,
    "db": "agent",
    "hooks_per_call": 1,
    "state_every": 1,
    "think_scale": 0,
    "iterations": _TURNS,
    "duration_s": None,
}
# agent.tools' hook script, restated so the tool side runs no file of PRISM's.
_HOOK = """\
import hashlib
import json
import sys

event = json.load(sys.stdin)
with open(sys.argv[1], "rb") as f:
    settings = f.read()
print(event["t"], event["c"], hashlib.blake2b(settings, digest_size=8).hexdigest())
"""
_TURN_SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE session(agent INTEGER PRIMARY KEY, turns INTEGER);
CREATE TABLE turns(agent INTEGER, turn INTEGER, body BLOB);
"""
_PRAGMAS = "PRAGMA busy_timeout = 30000; PRAGMA synchronous = FULL;"
_TURN_SQL = (
    "BEGIN IMMEDIATE; INSERT INTO turns VALUES (0, 0, randomblob(256)); "
    "INSERT INTO session VALUES (0, 1) "
    "ON CONFLICT(agent) DO UPDATE SET turns = turns + 1; COMMIT;"
)


def _part_ns(run: PrismRun, part: str) -> float:
    """The time per steady turn of `part` of rank 0's harness turns."""
    steady = run.raws["r0-steady"]
    return float(steady["turn_part_ns"][part]["ns"] / sum(steady["agent_ops"]))


def _hyperfine_ns(ctx: Ctx, part: str, commands: Sequence[str], *flags: str) -> float:
    """The mean time of `_TURNS` hyperfine runs of the first of `commands`, less
    the means of the rest, its baselines."""
    out = ctx.out / f"harness-{part}-hf.json"
    ctx.run(
        [ctx.tool, "-N", "--runs", str(_TURNS), *flags, "--export-json", str(out)]
        + list(commands)
    )
    times = hyperfine_times(json.loads(out.read_text()))
    means = [statistics.fmean(t) for t in times]
    return (means[0] - sum(means[1:])) * 1e9


def _transcript_ns(ctx: Ctx, control: bool) -> float:
    """The mean time of sh appending a 320-byte and a 1,000-byte line to a file,
    each by its own `>>`, which opens the file with O_APPEND, writes, and closes
    it, or under the control both through one open, less the start of sh."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        log = shlex.quote(f"{d}/session.jsonl")
        action, observation = "a" * 319, "o" * 999
        if control:
            work = f"exec 3>> {log}; printf '%s\\n' {action} >&3; "
            work += f"printf '%s\\n' {observation} >&3"
        else:
            work = f"printf '%s\\n' {action} >> {log}; "
            work += f"printf '%s\\n' {observation} >> {log}"
        return _hyperfine_ns(
            ctx, "transcript", [f"sh -c {shlex.quote(work)}", "sh -c :"]
        )


def _hooks_ns(ctx: Ctx, control: bool) -> float:
    """The mean time of python3 -I running the hook script on a 512-byte settings
    file with an action record on stdin."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        hook, settings, action = (Path(d, n) for n in ("hook.py", "s.json", "a.json"))
        hook.write_text(_HOOK)
        settings.write_bytes(b"s" * 512)
        action.write_text(json.dumps({"t": 0, "c": 0, "pad": "a" * 256}) + "\n")
        command = shlex.join(["python3", "-I", str(hook), str(settings)])
        return _hyperfine_ns(ctx, "hooks", [command], "--input", str(action))


def _db_ns(ctx: Ctx, control: bool) -> float:
    """The mean time of the sqlite3 CLI committing a turn's statements to a WAL
    database, less the time of a CLI that only sets the pragmas. A connection of
    this process holds the database open throughout, as the agent's connection
    stays open, so no timed CLI is its last connection, which would checkpoint the
    log as it closes."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        db = f"{d}/turns.sqlite"
        with closing(sqlite3.connect(db)) as conn:
            conn.executescript(_TURN_SCHEMA)
            commit, pragmas = (
                shlex.join(["sqlite3", db, sql])
                for sql in (f"{_PRAGMAS} {_TURN_SQL}", _PRAGMAS)
            )
            return _hyperfine_ns(ctx, "db", [commit, pragmas])


def _state_ns(ctx: Ctx, control: bool) -> float:
    """The mean time of sh reading a 4 KiB file with cat, writing the next 4 KiB
    version to a temporary file with cat, and renaming it over the file with mv,
    less the start of cat, cat, and mv."""
    with tempfile.TemporaryDirectory(dir=ctx.run_dir) as d:
        state, new, tmp = (shlex.quote(f"{d}/{n}") for n in ("s", "new", "s.tmp"))
        Path(d, "s").write_bytes(b"s" * 4096)
        Path(d, "new").write_bytes(b"n" * 4096)
        work = f"cat {state} > /dev/null; cat {new} > {tmp}; mv {tmp} {state}"
        start = "cat --version > /dev/null; " * 2 + "mv --version > /dev/null"
        commands = [f"sh -c {shlex.quote(c)}" for c in (work, start)]
        return _hyperfine_ns(ctx, "state", commands)


def _harness_part(
    part: str,
    statistic: str,
    tool_stat: Callable[[Ctx, bool], float],
    params: Mapping[str, Any] = _HARNESS,
) -> RatioCase:
    """The case of part `part` of the steady turns of `agent.tools` under
    `harness=home`, with `params`."""
    return RatioCase(
        id=f"agent.tools/harness-{part}",
        scenario="agent.tools",
        row=part,
        statistic=(
            f"mean time per turn of the {part} part of one agent's {_TURNS} steady "
            f"turns with harness=home, one call per turn and no think gaps: "
            f"{statistic}"
        ),
        params=params,
        reference="hyperfine",
        nodes=1,
        # One open per turn instead of one per record batch saves a flush and a
        # revalidation of the file per batch on NFS only, by close-to-open.
        control_beds=("nfs", "nfs4") if part == "transcript" else (),
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _part_ns(run, part),
        tool_stat=tool_stat,
        tolerance=_PART_TOLERANCE,
        exact_ranks=True,
    )


_CASES: tuple[RatioCase | OutcomeCase, ...] = (
    RatioCase(
        id="agent.session/steady-lstat",
        scenario="agent.session",
        row="lstat",
        statistic=(
            "mean time of one lstat of the steady lstat pass of one agent over its "
            "1,000 files in one directory; fio lstats 1,000 files of 4 KiB in one "
            "directory, the same count and shape with other file sizes"
        ),
        params={
            "agents_per_rank": 1,
            "duration_s": 10,
            "think_ms": 0,
            "num_files": 1000,
            "files_per_dir": 1000,
        },
        reference="fio",
        nodes=1,
        control_beds=(),
        prepare=lambda ctx: _filestat_job(
            ctx, "steady-lstat", "lstat", 1, "time_based=1\nruntime=10"
        ),
        floor_ns=FLOOR_NS,
        prism_stat=_lstat_ns,
        tool_stat=lambda ctx, control: _fio(ctx, "steady-lstat").mean_ns,
        exact_ranks=True,
    ),
    RatioCase(
        id="agent.session/probe-stat-herd",
        scenario="agent.session",
        row="stat",
        statistic=(
            f"median time of one stat by {_HERD_AGENTS} agents at once, "
            f"{_HERD_OPS} each, of their own 1,000 files of 4 KiB; fio runs "
            f"{_HERD_AGENTS} jobs of {_HERD_OPS} stats of their own 1,000 files "
            "of 4 KiB"
        ),
        params={
            "agents_per_rank": _HERD_AGENTS,
            "total_bytes": 4096000,
            "size_distribution": "fixed",
            "probes": ["stat"],
            "probe_ops": _HERD_OPS,
            "probe_gap_ms": 0,
            "duration_s": 2,
        },
        reference="fio",
        nodes=1,
        control_beds=(),
        prepare=lambda ctx: _filestat_job(
            ctx, "probe-stat-herd", "stat", _HERD_AGENTS, f"number_ios={_HERD_OPS}"
        ),
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, "op-stat"),
        tool_stat=_stat_herd_ns,
        exact_ranks=True,
    ),
    RatioCase(
        id="agent.session/probe-grep",
        scenario="agent.session",
        row="grep",
        statistic=(
            "median time of one agent reading every file of its warm workspace; "
            "find and cat read the warm seeded tree it copies, less the start of "
            "find and one cat"
        ),
        params=_GREP,
        reference="hyperfine",
        nodes=1,
        control_beds=("any",),
        prepare=_grep_tree,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, "op-grep"),
        tool_stat=_grep_ns,
        exact_ranks=True,
    ),
    *(_tools_call(cls) for cls in get_args(HerdClass)),
    *(_tools_herd(cls, n) for n in (16, 64) for cls in _TOOLS_HERD_CLASSES),
    RatioCase(
        id="swarm.sqlite/private-wal",
        scenario="swarm.sqlite",
        row="commit",
        statistic=(
            "mean time of one committed transaction, a counter increment and a "
            "256-byte row insert, to a private WAL database with synchronous=full; "
            "the sqlite3 CLI commits the same statements, less the time of a CLI "
            "that only sets the pragmas"
        ),
        params={
            "share": "private",
            "journal": "wal",
            "synchronous": "full",
            "txns_per_rank": 2000,
            "row_size": _ROW_SIZE,
            "duration_s": None,
        },
        reference="sqlite3",
        nodes=1,
        # A rollback journal syncs more per commit than WAL, which costs time on
        # these filesystems only. A control that skips the syncs instead would
        # commit in a few us, below the floor, which then decides the verdict.
        control_beds=_SYNC_BEDS,
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _mean_ns(run, "txn"),
        tool_stat=lambda ctx, control: _txn_ns(
            ctx, 2000, "delete" if control else "wal"
        ),
        exact_ranks=True,
    ),
    RatioCase(
        id="swarm.sqlite/host-readers",
        scenario="swarm.sqlite",
        row="commit",
        statistic=(
            "mean time of one committed transaction, a counter increment and a "
            "256-byte row insert, to a WAL database with synchronous=full that 4 "
            "reader processes read back to back, each read the counter and the "
            "newest row; the sqlite3 CLI commits the same statements while 4 "
            "sqlite3 processes run the same read back to back, less the time of a "
            "CLI that only sets the pragmas"
        ),
        params={
            "share": "host",
            "journal": "wal",
            "synchronous": "full",
            "readers_per_rank": 4,
            "txns_per_rank": 2000,
            "row_size": _ROW_SIZE,
            "duration_s": None,
        },
        reference="sqlite3",
        nodes=1,
        # A rollback journal syncs more per commit than WAL, which costs time on
        # these filesystems only.
        control_beds=_SYNC_BEDS,
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _mean_ns(run, "txn"),
        tool_stat=lambda ctx, control: _txn_ns(
            ctx, 2000, "delete" if control else "wal", "--readers", 4
        ),
        exact_ranks=True,
    ),
    RatioCase(
        id="swarm.sqlite/sessions",
        scenario="swarm.sqlite",
        row="commit",
        statistic=(
            f"mean time of one committed transaction of {_SESSIONS} sessions at "
            "once, 500 each, a counter increment and a 256-byte row insert, each to "
            f"its own WAL database with synchronous=full; {_SESSIONS} sqlite3 CLI "
            "streams at once commit the same statements, each to its own database, "
            "less the time of a CLI that only sets the pragmas"
        ),
        params={
            "share": "private",
            "journal": "wal",
            "synchronous": "full",
            "sessions_per_rank": _SESSIONS,
            "txns_per_rank": 500,
            "row_size": _ROW_SIZE,
            "duration_s": None,
        },
        reference="sqlite3",
        nodes=1,
        control_beds=_SYNC_BEDS,
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _mean_ns(run, "txn"),
        tool_stat=_sessions_ns,
        exact_ranks=True,
    ),
    OutcomeCase(
        id="swarm.sqlite/shared-cross-node",
        scenario="swarm.sqlite",
        row="faults",
        statistic=(
            "faults per transaction of one database that writers on 2 nodes share, "
            "500 transactions each: a failed integrity check, each increment the "
            "counter is off by, and each missing, repeated, or unwritten row; the "
            "sqlite3 CLI commits the same statements, and its random row bodies "
            "cannot show a wrong body"
        ),
        params={
            "share": "file",
            "journal": "delete",
            "synchronous": "full",
            "placement": "cross_node",
            "txns_per_rank": 500,
            "row_size": _ROW_SIZE,
            "duration_s": None,
        },
        reference="sqlite3",
        nodes=2,
        control_beds=(),
        prepare=lambda ctx: None,
        min_trials=2000,
        prism_stat=lambda run: _semantics_count(run, "fcntl_exclusion"),
        tool_stat=_shared_faults,
        min_ranks=2,
        tool_per_rank=True,
    ),
    OutcomeCase(
        id="coord.append/cross-node",
        scenario="coord.append",
        row="lost",
        statistic=(
            "share of 512-byte records appended to one log from 2 nodes, 10,000 per "
            "writer through one held O_APPEND fd, that no intact chunk of the log "
            "holds; bash appends the same count and size of records with printf"
        ),
        params={"records_per_rank": 10_000, "record_size": _RECORD_SIZE},
        reference="bash",
        nodes=2,
        control_beds=("any",),
        prepare=lambda ctx: None,
        min_trials=10_000,
        prism_stat=_prism_lost,
        tool_stat=_appends_lost,
        min_ranks=2,
        tool_per_rank=True,
    ),
    OutcomeCase(
        id="coord.lock/flock",
        scenario="coord.lock",
        row="violations",
        statistic=(
            "violations per increment of one counter under flock, 2,000 per writer "
            "of 2 or more: each lost update, each increment that found the owner "
            "slot marked by another holder, and the slot left marked; flock(1) "
            "guards the same read and rewrite of a counter and the same owner slot, "
            "counted by the same rule"
        ),
        params={"lock_kind": "flock", "ops_per_rank": 2000, "duration_s": None},
        reference="flock",
        nodes=1,
        control_beds=("any",),
        prepare=lambda ctx: None,
        min_trials=4000,
        prism_stat=lambda run: _semantics_count(run, "flock_exclusion"),
        tool_stat=_lock_violations,
        min_ranks=_LOCK_CONTENDERS,
        tool_per_rank=True,
    ),
    *(_held_writer(flush) for flush in ("none", "fdatasync", "fsync")),
    OutcomeCase(
        id="swarm.board/held-writer-tail",
        scenario="swarm.board",
        row="late",
        statistic=(
            "share of generations of 16 posts of 1 KiB, appended with flush=none "
            "through the board fd one writer holds open with O_APPEND, that a reader "
            "on the other node did not see within 120 s, 50 generations judged by 4 "
            "readers; tail_follow.sh appends 100 such generations to a log, one every "
            "0.1 s, and tail -F on the other node follows it until every generation "
            "arrives or 130 s pass"
        ),
        params={
            "publish": "append",
            "writer_fd": "held",
            "flush": "none",
            "check": "size",
            "post_size": 1024,
            "posts_per_flush": 16,
            "flushes": 50,
            "flush_interval_ms": 100,
            "timeout_s": 120,
            "duration_s": None,
            "placement": "cross_node",
        },
        reference="tail",
        nodes=2,
        control_beds=(),
        prepare=lambda ctx: None,
        min_trials=200,
        prism_stat=lambda run: _semantics_count(run, "visible_within_timeout"),
        tool_stat=_tail_missed,
        min_ranks=2,
        tool_per_rank=True,
    ),
    _forum("same_size"),
    _forum("shrink"),
    RatioCase(
        id="swarm.eventlog/append",
        scenario="swarm.eventlog",
        row="append",
        statistic=(
            "mean time of one append of a 4 KiB record with its fdatasync, 2,000 "
            "to one file; fio appends 2,000 writes of 4 KiB to a new file with an "
            "fdatasync after each, its mean write time plus its mean sync time"
        ),
        params=_APPEND | {"flush": "fdatasync"},
        reference="fio",
        nodes=1,
        # A control with no flush would append in a few us, below the floor.
        control_beds=_SYNC_BEDS,
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=_record_ns,
        tool_stat=lambda ctx, control: _fio_record_ns(
            ctx, "append", "fdatasync=2" if control else "fdatasync=1"
        ),
        exact_ranks=True,
    ),
    RatioCase(
        id="swarm.eventlog/append-buffered",
        scenario="swarm.eventlog",
        row="append",
        statistic=(
            "median time of one append of a 4 KiB record with no flush, 2,000 to "
            "one file; fio's median write time of the same 2,000 appends with no "
            "sync"
        ),
        params=_APPEND,
        reference="fio",
        nodes=1,
        control_beds=(),
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, "append"),
        tool_stat=lambda ctx, control: (
            fio_clat(_fio_append(ctx, "append-buffered", "")).p50_ns
        ),
        exact_ranks=True,
    ),
    RatioCase(
        id="swarm.eventlog/append-sync-every",
        scenario="swarm.eventlog",
        row="append",
        statistic=(
            "mean time of one append of a 4 KiB record with its share of an fsync "
            "every 16 records, 2,000 to one file; fio appends the same writes with "
            "fsync=16, its mean write time plus its sync time per write"
        ),
        params=_APPEND | {"flush": "fsync", "flush_every": 16},
        reference="fio",
        nodes=1,
        control_beds=_SYNC_BEDS,
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=_record_ns,
        tool_stat=lambda ctx, control: _fio_record_ns(
            ctx, "append-sync-every", "fsync=8" if control else "fsync=16"
        ),
        exact_ranks=True,
    ),
    RatioCase(
        id="swarm.eventlog/seal",
        scenario="swarm.eventlog",
        row="seal",
        statistic=(
            "median time of one seal of a 4 MiB segment of 4 KiB records: fsync, "
            "close, rename, one manifest line, and the next segment's create, which "
            "the last of the 10 seals skips; sh runs sync, mv, printf, and : on a "
            "4 MiB file that head left unsynced, less the start of sync and mv"
        ),
        params=_EVENTLOG | {"records_per_writer": 10240, "segment_bytes": "4MiB"},
        reference="hyperfine",
        nodes=1,
        control_beds=("ext4", "xfs"),
        prepare=lambda ctx: None,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, "seal"),
        tool_stat=_seal_ns,
        exact_ranks=True,
    ),
    _stat_event("create", "a new file"),
    _stat_event("touch", "a new mtime of a file"),
    _stat_event("delete", "the removal of a file"),
    OutcomeCase(
        id="coord.visibility/events-nested-dirmtime",
        scenario="coord.visibility",
        row="missed",
        statistic=(
            "share of polls by the directory's mtime that never saw a file created "
            "in its subdirectory, 100 rounds of one pair on one node, each 0.5 s "
            "long; visibility_poll.sh creates such a file every 2.5 s and polls the "
            "same way with bash builtins, so both sides miss every round on every "
            "filesystem"
        ),
        params={
            "event": "nested_create",
            "poll": "dir_mtime",
            "pairing": "same_node",
            "rounds": _POLL_ROUNDS,
            "duration_s": None,
            "timeout_s": 0.5,
        },
        reference="bash",
        nodes=1,
        control_beds=("any",),
        prepare=lambda ctx: None,
        min_trials=200,
        prism_stat=lambda run: _semantics_count(run, "visible_within_timeout"),
        tool_stat=_nested_missed,
        min_ranks=2,
        tool_per_rank=True,
    ),
    _history("history", 1),
    _history("key_dirs", 4),
    OutcomeCase(
        id="swarm.publish/reap-holder",
        scenario="swarm.publish",
        row="enotempty",
        statistic=(
            "share of the removals of 8 attempts of 10 files that met ENOTEMPTY or "
            "EBUSY while the publisher holds the attempt's MANIFEST open; "
            "reap_holder.sh removes 8 copies of such an attempt with rm -rf while "
            "its shell holds the copy's MANIFEST open"
        ),
        params=_REAP,
        reference="rm",
        nodes=1,
        control_beds=("nfs", "nfs4"),
        prepare=lambda ctx: _attempt(ctx.run_dir / "src", _REAP),
        min_trials=16,
        prism_stat=_enotempty,
        tool_stat=_reap_failed,
        min_ranks=2,
    ),
    RatioCase(
        id="swarm.publish/blob-refresh",
        scenario="swarm.publish",
        row="evaluate",
        statistic=(
            "median time of one refresh of a warm blob: a read of CURRENT and of "
            "the 256 MiB attempt it names, its MANIFEST and its one file; sh reads "
            "the same three files of a warm copy with cat, cat, and dd, less the "
            "start of the same three on /dev/null"
        ),
        params=_BLOB,
        reference="hyperfine",
        nodes=1,
        control_beds=("any",),
        prepare=_blob,
        floor_ns=FLOOR_NS,
        prism_stat=lambda run: _p50_ns(run, "evaluate"),
        tool_stat=_refresh_ns,
        min_ranks=2,
    ),
    _harness_part(
        "transcript",
        "the action record before the call and the observation record after it, "
        "each appended by an open with O_APPEND, a write, and a close; sh appends "
        "a 320-byte and a 1,000-byte line, about the sizes of those records, each "
        "by its own >>, less the start of sh",
        _transcript_ns,
    ),
    _harness_part(
        "hooks",
        "python3 -I runs the hook script on the 512-byte settings file with the "
        "call's action record on stdin; hyperfine runs python3 -I on the same "
        "script and inputs",
        _hooks_ns,
    ),
    _harness_part(
        "db",
        "a 256-byte row insert and the session row's upsert committed to the "
        "agent's WAL database with synchronous=full, in turns that append no "
        "transcript record, run no hook, and rewrite no state file; the sqlite3 "
        "CLI commits the same statements to such a database that another "
        "connection holds open, less the time of a CLI that only sets the pragmas",
        _db_ns,
        # On a journaling filesystem the commit's sync also flushes the journal,
        # which holds the turn's other file changes and none of the CLI's, so
        # only the tool calls' own changes are left in it.
        _HARNESS | {"records_per_call": 0, "hooks_per_call": 0, "state_every": 0},
    ),
    _harness_part(
        "state",
        "the 4 KiB state file read whole, its next version written to a temporary "
        "file, and the rename over the state file; sh runs cat, cat into a "
        "temporary file, and mv on 4 KiB files, less the start of cat, cat, and mv",
        _state_ns,
    ),
)

CASES: dict[str, RatioCase | OutcomeCase] = {c.id: c for c in _CASES}
"""Every case by id."""
