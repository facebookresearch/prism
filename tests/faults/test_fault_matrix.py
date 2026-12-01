# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The planted-fault matrix of `tools/fault_matrix.py`: the checked-in matrix has one
cell per fault for every registered benchmark, each stored fault breaks the file or
directory it names, and `verdict` holds a run to its cell."""

import ast
import builtins
import contextlib
import errno
import functools
import io
import json
import logging
import os
import pathlib
import re
import shutil
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import fault_matrix
import pytest
import smoke
from fault_matrix import (
    Absorbed,
    Caught,
    Cell,
    Counted,
    Elsewhere,
    NotApplicable,
    NotCaught,
    verdict,
)
from support.fds import held
from support.ranks import HANG_S, HOLD_S

from prism_bench import cli
from prism_bench.errors import ErrorKind
from prism_bench.runner import validate_model
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.selftest import SleepParams, SleepScenario
from prism_bench.scenarios.swarm_board import _RACE_PROPERTY, BoardParams, _properties
from prism_bench.scenarios.swarm_sqlite import _SCHEMA

FAULTS = list(fault_matrix.FAULTS)
PLAN_JOB, RETRIED = fault_matrix._plan_job, fault_matrix._retried
RUN, LAUNCH = smoke.run, smoke.launch_run
LOAD_UNCOVERED = fault_matrix.load_uncovered


@pytest.fixture(autouse=True)
def compound_runs_through_smoke_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send a compound fault's run, the job of a plan, through a test's fake of
    `smoke.run`, with its params file, and skip its healthy retry, so no test that
    runs `main` launches ranks it did not fake. `smoke.run` itself still
    launches. No run is listed as uncovered, whatever the checked-in list says,
    and a compound run gets one try."""

    def launch(
        name: str, options: list[str], records: Path, *rest: Any
    ) -> tuple[dict[str, Any] | None, int, str]:
        if smoke.run is RUN:
            return LAUNCH(name, options, records, *rest)
        return smoke.run(
            name, Path(options[1]), records.parent / "target", records, *rest
        )

    monkeypatch.setattr(
        fault_matrix, "_plan_job", lambda name, work: (work, str(work / "params.json"))
    )
    monkeypatch.setattr(fault_matrix, "_retried", lambda *args: "")
    monkeypatch.setattr(smoke, "launch_run", launch)
    none = {fault: frozenset[str]() for fault in fault_matrix.COMPOUNDS}
    monkeypatch.setattr(fault_matrix, "load_uncovered", lambda: none)
    monkeypatch.setattr(fault_matrix, "FIRE_TRIES", 1)


class MatrixTeardownOSError(SleepScenario):
    """Raise an unhandled `OSError` in teardown."""

    name = "test.matrix_teardown_os_error"

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        raise OSError(errno.ENOTEMPTY, "planted ENOTEMPTY", "d0")


def test_a_matrix_rank_prints_the_traceback_of_an_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A matrix rank prints the traceback of an unhandled `OSError`, which
    `prism run` prints only under `--log-level debug`. A `prism run` after the
    rank's run, in the same process, prints none."""
    cls = MatrixTeardownOSError
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setenv("PRISM_RANK", "0")
    monkeypatch.setenv("PRISM_WORLD_SIZE", "1")
    monkeypatch.setenv("PRISM_LOCAL_RANK", "0")
    monkeypatch.setenv("PRISM_LOCAL_WORLD_SIZE", "1")
    args = [
        "run",
        cls.name,
        "--target",
        str(tmp_path),
        "--out",
        str(tmp_path / "out"),
        "--set",
        "ops=1",
        "--set",
        "tolerance_ns=1000000000",
    ]
    root = logging.getLogger()
    level = root.level
    monkeypatch.setattr(root, "handlers", [])
    runner_log = logging.getLogger("prism_bench.runner")
    runner_log.setLevel(logging.NOTSET)
    try:
        assert cli.main(args) == 4
        assert fault_matrix.UNHANDLED not in capsys.readouterr().err

        assert fault_matrix.rank_main(args) == 4
        assert fault_matrix.UNHANDLED in capsys.readouterr().err

        assert cli.main(args) == 4
        assert fault_matrix.UNHANDLED not in capsys.readouterr().err
    finally:
        runner_log.setLevel(logging.NOTSET)
        root.setLevel(level)


def test_checked_in_matrix_has_every_benchmark() -> None:
    """The matrix has one row per smoke row, so every mode row has cells too."""
    assert sorted(fault_matrix.load()) == sorted(json.loads(smoke.PARAMS.read_text()))


HANG = """echo "rank 1 waits for rank 0" >&2
echo "rank 0 never answers" >&2
sleep 1000 &
echo $! > "$CHILD.part"
mv "$CHILD.part" "$CHILD"
wait
"""
"""A `prism launch` that never ends: it prints two stderr lines, starts a child that
never ends either, names its pid in the file `$CHILD` once whole, and waits."""


def _gone(pid: int) -> bool:
    """Whether process `pid` has exited within `HANG_S`, waiting for the kernel to
    finish a kill already sent. A zombie has exited, and so has one reaped between
    the open of its stat and the read, which then raises ESRCH (proc(5))."""
    stat = Path(f"/proc/{pid}/stat")
    deadline = time.monotonic() + HANG_S
    while time.monotonic() < deadline:
        try:
            if stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (FileNotFoundError, ProcessLookupError):
            return True
        time.sleep(0.01)
    return False


def test_a_run_that_never_ends_fails_as_timed_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run still going at its limit has its launcher and every process of its
    group killed, and fails its cell as `timed out` with its last stderr lines. A
    host too slow to start the fake launcher's child before the limit only doubles
    the limit for another try, so the test assumes nothing of the host's speed."""
    script = tmp_path / "hang.sh"
    script.write_text(HANG)
    child = tmp_path / "child"
    monkeypatch.setattr(smoke, "PRISM", ["/bin/sh", str(script)])
    monkeypatch.setenv("CHILD", str(child))
    limit, tries = 0.25, 0
    while not child.exists():
        limit, tries = limit * 2, tries + 1
        out = tmp_path / f"out{tries}"
        run = fault_matrix._run_one("metadata.stat", None, out, {}, None, limit)
    problem = fault_matrix._problem("metadata.stat", None, None, run, None)
    assert (problem, run.output, run.took >= limit, _gone(int(child.read_text()))) == (
        f"timed out after {limit:g} s",
        "rank 1 waits for rank 0\nrank 0 never answers",
        True,
        True,
    )


TAKEN = (
    "exit 2, 0 records\nprism: error: rank 0 cannot listen on port 45201: Address "
    "already in use; set PRISM_RDZV or PRISM_PORT to a free port\n"
)
"""The output of a run whose port another process took before rank 0 listened."""


@pytest.mark.parametrize(
    ("failures", "output", "expected"),
    [
        pytest.param(0, TAKEN, (0, True, 1), id="first-try"),
        pytest.param(1, TAKEN, (1, True, 2), id="taken-once"),
        pytest.param(2, TAKEN, (2, True, 3), id="taken-twice"),
        pytest.param(3, TAKEN, (2, False, 3), id="taken-every-try"),
        pytest.param(
            1,
            "exit 2, 0 records\nprism: error: other\n",
            (0, False, 1),
            id="other-error",
        ),
    ],
)
def test_a_run_whose_port_was_taken_runs_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failures: int,
    output: str,
    expected: tuple[int, bool, int],
) -> None:
    """A try that wrote no record because its port was taken runs again in a
    cleared directory, up to 3 tries, and any other failure runs once."""
    tries: list[list[Path]] = []

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any] | None, int, str]:
        tries.append(sorted(target.iterdir()))
        (target / "left-by-a-try").touch()
        if len(tries) <= failures:
            return None, 2, output
        return {"status": "ok", "error": None}, 0, ""

    monkeypatch.setattr(smoke, "run", run)
    got = fault_matrix._run_one("data.write", None, tmp_path, {}, None, 60.0)
    assert (got.port_retries, got.record is not None, len(tries)) == expected
    assert tries == [[]] * len(tries)


def test_a_run_limit_adds_the_waits_its_params_allow() -> None:
    """60 s for any run, 11 s for the tool's hold and late start, and 3 times each
    wait that the params bound: `timeout_s` of the row or the default, and
    `busy_timeout_ms` in seconds."""
    rows = json.loads(smoke.PARAMS.read_text())
    assert [
        fault_matrix.run_limit_s("metadata.stat", rows["metadata.stat"]),
        fault_matrix.run_limit_s("swarm.board", rows["swarm.board"]),
        fault_matrix.run_limit_s("swarm.board", {"duration_s": 2}),
        fault_matrix.run_limit_s("swarm.sqlite", rows["swarm.sqlite"]),
    ] == [71.0, 101.0, 347.0, 431.0]


def test_ci_shards_run_each_fault_run_once() -> None:
    """CI's twelve fault-matrix jobs, `--shard 1/12` to `12/12`, split the parts of
    the benchmarks that the tool runs, every one outside `ELSEWHERE`, with no part in
    two shards, and each benchmark's parts are 1 to n. The sizes of the checked-in
    matrix are not literal, since each new scenario changes them."""
    runs = {n for n, c in fault_matrix.load().items() if not isinstance(c, Elsewhere)}
    costs = fault_matrix.load_costs()
    split = [fault_matrix.shard(runs, f"{k}/12", costs) for k in range(1, 13)]
    parts = sorted(part for shard in split for part in shard)
    names = sorted({name for name, _, _ in parts})
    whole = all(
        sorted(p for b, p, _ in parts if b == name) == list(range(1, n + 1))
        for name, _, n in parts
    )
    assert (names, whole, all(split)) == (sorted(runs), True, True)


def test_a_shard_balances_benchmarks_by_cost() -> None:
    """The costliest benchmark goes first to the shard that costs least so far, the
    lowest on a tie, and a name without a cost weighs the median of the others, 4
    here: a 5 and b 4 open the shards, e 4 and c 3 even them at 8, and d 2 goes
    to the first."""
    costs = {"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0}
    names = ["e", "d", "c", "b", "a"]
    assert [fault_matrix.shard(names, f"{k}/2", costs) for k in (1, 2)] == [
        [("a", 1, 1), ("c", 1, 1), ("d", 1, 1)],
        [("b", 1, 1), ("e", 1, 1)],
    ]


def test_a_costly_benchmark_splits_into_parts() -> None:
    """A benchmark over `PART_S` splits into the fewest parts of at most `PART_S`,
    which land in different shards, and each part runs the clean run and every nth
    other run of the benchmark."""
    costs = {"big": 2.5 * fault_matrix.PART_S, "small": 1.0}
    assert [
        fault_matrix.shard(["big", "small"], f"{k}/3", costs) for k in (1, 2, 3)
    ] == [
        [("big", 1, 3), ("small", 1, 1)],
        [("big", 2, 3)],
        [("big", 3, 3)],
    ]


def test_each_part_of_a_split_benchmark_runs_its_clean_run_and_every_nth_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels: list[str] = []

    def run(*args: Any) -> tuple[dict[str, Any], int, str]:
        labels.append(args[5].get(fault_matrix.FAULT_ENV, "clean"))
        return {"status": "ok", "error": None}, 0, ""

    cells: dict[str, Cell] = {f: MISSED_OK for f in FAULTS}
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(
        fault_matrix, "load_costs", lambda: {"data.write": 2 * fault_matrix.PART_S}
    )
    monkeypatch.setattr(smoke, "run", run)
    got = []
    for k in (1, 2):
        labels.clear()
        out = ["--out", str(tmp_path / str(k)), "--jobs", "1"]
        fault_matrix.main([*out, "--shard", f"{k}/2"])
        got.append(list(labels))
    faults = list(FAULTS)
    assert got == [["clean", *faults[0::2]], ["clean", *faults[1::2]]]


@pytest.mark.parametrize("value", ["0/3", "4/3", "3", "a/3", ""])
def test_a_shard_outside_k_of_n_exits_2(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit) as stopped:
        fault_matrix.main(["--out", str(tmp_path), "--shard", value])
    assert (stopped.value.code, list(tmp_path.iterdir())) == (2, [])


def test_more_shards_than_benchmarks_exits_2(tmp_path: Path) -> None:
    """A shard with no benchmark would run nothing and pass, so `--shard` exits 2
    when N exceeds the benchmarks left after `--only`, before any run. N equal to
    them gives each shard one."""
    only = ["--only", "metadata.stat", "--only", "coord.lock"]
    with pytest.raises(SystemExit) as stopped:
        fault_matrix.main(["--out", str(tmp_path), *only, "--shard", "3/3"])
    assert (stopped.value.code, list(tmp_path.iterdir())) == (2, [])
    assert fault_matrix.shard(["b", "a"], "2/2") == [("b", 1, 1)]


def _write(tmp_path: Path, matrix: dict[str, Any]) -> Path:
    path = tmp_path / "fault_matrix.json"
    path.write_text(json.dumps(matrix))
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda m: m.pop("data.write"),
            "fault_matrix.json has no entry for data.write",
            id="missing-benchmark",
        ),
        pytest.param(
            lambda m: m.update({"data.no-such-benchmark": m["fio.job"]}),
            "fault_matrix.json names unregistered data.no-such-benchmark",
            id="unknown-benchmark",
        ),
        pytest.param(
            lambda m: m.update({"data.wirte@sparse": m["fio.job"]}),
            "fault_matrix.json names unregistered data.wirte@sparse",
            id="mode-row-of-unknown-benchmark",
        ),
        pytest.param(
            lambda m: m.update({"coord.lock": m["selftest.sleep"]}),
            "coord.lock needs one cell per fault",
            id="elsewhere-outside-its-benchmarks",
        ),
        pytest.param(
            lambda m: m["selftest.sleep"].update(
                {"tests": ["tests/unit/test_selftest.py::x"]}
            ),
            "selftest.sleep names missing tests tests/unit/test_selftest.py::x",
            id="elsewhere-names-a-missing-test",
        ),
        pytest.param(
            lambda m: m["data.write"].pop("estale"),
            "data.write needs one cell per fault, in FAULTS order",
            id="missing-cell",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {"estale": {"outcome": "not_caught", "status": "ok", "reason": ""}}
            ),
            "String should have at least 1 character",
            id="not-caught-without-reason",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {"estale": {"outcome": "not_caught", "reason": "r"}}
            ),
            "Field required",
            id="not-caught-without-status",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {"estale": {"outcome": "not_caught", "status": "failed", "reason": "r"}}
            ),
            "a not_caught cell that ends failed needs its error kind",
            id="not-caught-failed-without-kind",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {
                    "estale": {
                        "outcome": "not_caught",
                        "status": "ok",
                        "kind": "scenario_error",
                        "reason": "r",
                    }
                }
            ),
            "a not_caught cell that ends ok has no error kind",
            id="not-caught-ok-with-kind",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {"rename_lost": {"outcome": "counted", "reason": "r"}}
            ),
            "data.write rename_lost: only a judged fault can be counted",
            id="counted-fault-not-judged",
        ),
        pytest.param(
            lambda m: m["data.write"].update({"eio": {"outcome": "absorbed"}}),
            "data.write eio: only a benign or absorbable fault can be absorbed",
            id="absorbed-fault-neither-benign-nor-absorbable",
        ),
        pytest.param(
            lambda m: m["data.write"].update({"stale_read": {"outcome": "absorbed"}}),
            "data.write stale_read: an absorbed cell of an absorbable fault names "
            "the retried read",
            id="absorbable-without-reason",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {"foreign_entry": {"outcome": "absorbed"}}
            ),
            "data.write foreign_entry: an absorbed cell of an absorbable fault names "
            "the retried read",
            id="absorbable-entry-without-reason",
        ),
        pytest.param(
            lambda m: m["data.write"].update({"deleted": {"outcome": "absorbed"}}),
            "data.write deleted: only a benign or absorbable fault can be absorbed",
            id="absorbed-stored-fault-not-absorbable",
        ),
        pytest.param(
            lambda m: m["data.write"].update(
                {"short_read": {"outcome": "caught", "kind": "scenario_error"}}
            ),
            "data.write short_read: a benign fault's cell is absorbed or n/a",
            id="benign-fault-caught",
        ),
    ],
)
def test_matrix_rejects(tmp_path: Path, change: Any, message: str) -> None:
    matrix = json.loads(fault_matrix.MATRIX.read_text())
    change(matrix)
    with pytest.raises(ValueError, match=message):
        fault_matrix.load(_write(tmp_path, matrix))


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A target with the runner's empty workdir, first in path order, a dot file, an
    empty file, and two data files in one leaf directory."""
    (tmp_path / "a-workdir").mkdir()
    data = tmp_path / "data" / "d0"
    data.mkdir(parents=True)
    (tmp_path / "data" / ".marker").write_bytes(b"m")
    (data / "a").write_bytes(b"")
    (data / "b").write_bytes(b"0123")
    (data / "c").write_bytes(b"wxyz!")
    return tmp_path


@pytest.mark.parametrize(
    ("fault", "hit", "after"),
    [
        ("corrupt_byte", "data/d0/b", {"a": b"", "b": b"01\xcd3", "c": b"wxyz!"}),
        ("truncate", "data/d0/b", {"a": b"", "b": b"01", "c": b"wxyz!"}),
        ("lost_write", "data/d0/b", {"a": b"", "b": bytes(4), "c": b"wxyz!"}),
        ("other_file", "data/d0/b", {"a": b"", "b": b"wxyz!", "c": b"wxyz!"}),
        ("deleted", "data/d0/a", {"b": b"0123", "c": b"wxyz!"}),
    ],
)
def test_stored_fault_breaks_the_first_file(
    tree: Path, fault: str, hit: str, after: dict[str, bytes]
) -> None:
    """Dot files and the workdir are never hit, and data faults skip empty files."""
    planted = fault_matrix.FAULTS[fault]
    assert isinstance(planted, fault_matrix.StoredFault)
    assert planted.plant(tree, tree / "a-workdir", fault_matrix.Place()) == tree / hit
    d0 = tree / "data" / "d0"
    assert {p.name: p.read_bytes() for p in sorted(d0.iterdir())} == after
    assert (tree / "data" / ".marker").read_bytes() == b"m"


def test_dir_to_file_replaces_the_first_leaf_directory(tree: Path) -> None:
    planted = fault_matrix.FAULTS["dir_to_file"]
    assert isinstance(planted, fault_matrix.StoredFault)
    place = fault_matrix.Place()
    assert planted.plant(tree, tree / "a-workdir", place) == tree / "data" / "d0"
    assert (tree / "data" / "d0").read_bytes() == b""
    assert sorted(p.name for p in (tree / "data" / ".d0.moved").iterdir()) == [
        "a",
        "b",
        "c",
    ]
    assert (tree / "a-workdir").is_dir()


def test_foreign_entry_lands_in_the_first_leaf_directory(tree: Path) -> None:
    """`foreign_entry` leaves an empty `.nfs` file in the first leaf directory and
    changes no other entry."""
    planted = fault_matrix.FAULTS["foreign_entry"]
    assert isinstance(planted, fault_matrix.StoredFault)
    got = planted.plant(tree, tree / "a-workdir", fault_matrix.Place())
    d0 = tree / "data" / "d0"
    assert (got, {p.name: p.read_bytes() for p in sorted(d0.iterdir())}) == (
        d0 / ".nfs000000000001",
        {".nfs000000000001": b"", "a": b"", "b": b"0123", "c": b"wxyz!"},
    )


def test_foreign_entry_lands_beside_the_first_file_without_a_leaf(
    tmp_path: Path,
) -> None:
    """With its files directly in the workdir, which is no leaf it may break, a
    benchmark gets the `.nfs` file there, and an empty target gets none."""
    planted = fault_matrix.FAULTS["foreign_entry"]
    assert isinstance(planted, fault_matrix.StoredFault)
    workdir = tmp_path / "w"
    workdir.mkdir()
    assert planted.plant(tmp_path, workdir, fault_matrix.Place()) is None
    (workdir / "counter-0").write_bytes(b"0")
    got = planted.plant(tmp_path, workdir, fault_matrix.Place())
    assert (got, sorted(p.name for p in workdir.iterdir())) == (
        workdir / ".nfs000000000001",
        [".nfs000000000001", "counter-0"],
    )


def test_foreign_entry_lands_in_the_directories_its_place_gives(
    tmp_path: Path,
) -> None:
    """Where the first leaf is an empty directory that no check lists, as rank0/ of
    a workflow tree is, `Place.entries` puts the `.nfs` file in the source tree
    the phase lists, and breaks nothing while no directory matches, so the fault
    lands at a later phase or verify that finds one."""
    run = tmp_path / "prism-workflow" / "run"
    (run / "rank0").mkdir(parents=True)
    (run / "src" / "d0000").mkdir(parents=True)
    (run / "src" / "d0000" / "f00000000").write_bytes(b"x")
    planted = fault_matrix.FAULTS["foreign_entry"]
    assert isinstance(planted, fault_matrix.StoredFault)
    workdir = tmp_path / "w"
    later = fault_matrix.Place(entries=("*/rank0/extract0/*",))
    assert planted.plant(tmp_path, workdir, later) is None
    assert planted.plant(tmp_path, workdir, fault_matrix.Place()) == (
        run / "rank0" / ".nfs000000000001"
    )
    listed = fault_matrix.Place(entries=("*/src/*",))
    assert planted.plant(tmp_path, workdir, listed) == (
        run / "src" / "d0000" / ".nfs000000000001"
    )
    assert sorted(p.name for p in (run / "src" / "d0000").iterdir()) == [
        ".nfs000000000001",
        "f00000000",
    ]


def test_foreign_entry_lands_where_each_benchmark_lists_it() -> None:
    """The benchmarks whose first leaf no check lists get the directory that their
    phase lists, or that verify judges."""
    assert {
        name: place.entries
        for name, place in fault_matrix.PLACES.items()
        if place.entries
    } == {
        "agent.tools": ("*/agent0/ws/*",),
        "swarm.checkout": ("*/repo.git/refs/heads/exp",),
        "workflow.copy_tree": ("*/src/*",),
        "workflow.tar": ("*/src/*",),
        "workflow.untar": ("*/rank0/extract0/*",),
    }


@pytest.mark.parametrize(
    ("fault", "place", "body", "hit", "after"),
    [
        pytest.param(
            "corrupt_byte", {"byte": 0}, b"0123", "b", b"\xcf123", id="first-byte"
        ),
        pytest.param(
            "corrupt_byte", {"byte": -1}, b"0123", "b", b"012\xcc", id="last-byte"
        ),
        pytest.param("lost_write", {}, bytes(4), None, bytes(4), id="zeros-stay"),
    ],
)
def test_stored_fault_follows_its_place(
    tmp_path: Path,
    fault: str,
    place: dict[str, Any],
    body: bytes,
    hit: str | None,
    after: bytes,
) -> None:
    """`corrupt_byte` flips the byte that `Place.byte` names, and `lost_write`
    breaks nothing in a file that holds only zeros, since it would change no
    byte."""
    (tmp_path / "b").write_bytes(body)
    planted = fault_matrix.FAULTS[fault]
    assert isinstance(planted, fault_matrix.StoredFault)
    got = planted.plant(tmp_path, tmp_path / "w", fault_matrix.Place(**place))
    assert (got, (tmp_path / "b").read_bytes()) == (
        None if hit is None else tmp_path / hit,
        after,
    )


def _archive(members: dict[str, bytes]) -> bytes:
    """Return a zip archive that stores `members` uncompressed, as torch.save
    writes one."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return out.getvalue()


@pytest.mark.parametrize(
    ("archives", "flipped"),
    [
        pytest.param(
            [{"archive/data.pkl": b"pickle", "archive/data/0": b"tensor"}] * 2,
            96,
            id="first-tensor",
        ),
        pytest.param([{"archive/data.pkl": b"pickle"}], None, id="no-tensor"),
    ],
)
def test_corrupt_byte_lands_in_the_first_tensor_of_a_shard(
    tmp_path: Path, archives: list[dict[str, bytes]], flipped: int | None
) -> None:
    """In a DCP shard, torch.save archives one after another, `corrupt_byte` flips
    the first byte of the first `data/<n>` member, which a load reads into a
    tensor: `archive/data.pkl` takes a 30-byte header, its 16-byte name, and 6
    bytes, so the tensor's header starts at 52 and its data at 52 + 30 + 14. A
    shard with no tensor is left as it was."""
    shard = b"".join(_archive(members) for members in archives)
    (tmp_path / "__0_0.distcp").write_bytes(shard)
    planted = fault_matrix.FAULTS["corrupt_byte"]
    assert isinstance(planted, fault_matrix.StoredFault)
    place = fault_matrix.PLACES["checkpoint.dcp_load"]
    got = planted.plant(tmp_path, tmp_path / "w", place)
    after = (tmp_path / "__0_0.distcp").read_bytes()
    changed = [i for i, (a, b) in enumerate(zip(shard, after)) if a != b]
    assert (got is not None, changed) == (
        flipped is not None,
        [] if flipped is None else [flipped],
    )
    if flipped is not None:
        assert after[flipped : flipped + 6] == b"\x8bensor"


@pytest.mark.integration
def test_corrupt_byte_lands_in_the_sqlite_counter_row(tmp_path: Path) -> None:
    """In a `swarm.sqlite` database, `corrupt_byte` flips the last byte of page 2,
    the serial type of the counter row's `n`, so the first increment reads a
    malformed record. Building the database waits on SQLite's syncs to disk, and the
    test took over 2 s in two floor-check runs on CI, so it runs with the integration
    tests."""
    db = tmp_path / "r00000.sqlite"
    with contextlib.closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.executescript(_SCHEMA)
    before = db.read_bytes()
    planted = fault_matrix.FAULTS["corrupt_byte"]
    assert isinstance(planted, fault_matrix.StoredFault)
    got = planted.plant(tmp_path, tmp_path / "w", fault_matrix.PLACES["swarm.sqlite"])
    after = db.read_bytes()
    assert (got, before[8186:8192], after[8186:8192]) == (
        db,
        b"\x00\x03\x00\x03\x00\x08",
        b"\x00\x03\x00\x03\x00\xf7",
    )
    with (
        contextlib.closing(sqlite3.connect(db, isolation_level=None)) as conn,
        pytest.raises(sqlite3.DatabaseError, match="malformed"),
    ):
        conn.execute("UPDATE counter SET n = n + 1 WHERE id = 0")


def test_stored_fault_without_a_target_breaks_nothing(tmp_path: Path) -> None:
    (tmp_path / "prism-run").mkdir()
    for name in FAULTS[:6]:
        planted = fault_matrix.FAULTS[name]
        assert isinstance(planted, fault_matrix.StoredFault)
        place = fault_matrix.Place()
        assert planted.plant(tmp_path, tmp_path / "prism-run", place) is None, name


BROKEN = "/t/d0/f0"
CAUGHT = Caught(outcome="caught", kind=ErrorKind.VERIFY_MISMATCH)
MISSED_OK = NotCaught(outcome="not_caught", status="ok", reason="r")
MISSED_FAILED = NotCaught(
    outcome="not_caught", status="failed", kind=ErrorKind.SCENARIO_ERROR, reason="r"
)


def _record(status: str, kind: str | None = None, message: str = "") -> dict[str, Any]:
    error = None if kind is None else {"kind": kind, "message": message, "rank": 0}
    return {"status": status, "error": error}


@pytest.mark.parametrize(
    ("cell", "record", "broken", "read", "problem"),
    [
        pytest.param(None, _record("ok"), [], True, "", id="clean-ok"),
        pytest.param(
            None,
            _record("failed", "scenario_error", "x"),
            [],
            True,
            "the clean run ended failed",
            id="clean-failed",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [BROKEN],
            True,
            "",
            id="caught-names-path",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", "1 missing in /t/d0"),
            [BROKEN],
            True,
            "not caught (verify_mismatch), the matrix says caught (verify_mismatch): "
            "failed, '1 missing in /t/d0'",
            id="directory-names-no-path",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", "a tensor differs"),
            [BROKEN],
            True,
            "not caught (verify_mismatch), the matrix says caught (verify_mismatch): "
            "failed, 'a tensor differs'",
            id="message-without-path",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "io_error", f"{BROKEN} gave 0 bytes"),
            [BROKEN],
            True,
            "caught (io_error), the matrix says caught (verify_mismatch): failed, "
            "'/t/d0/f0 gave 0 bytes'",
            id="wrong-kind",
        ),
        pytest.param(
            CAUGHT,
            _record("ok"),
            [BROKEN],
            True,
            "not caught (ok), the matrix says caught (verify_mismatch): ok, ''",
            id="caught-cell-run-ok",
        ),
        pytest.param(MISSED_OK, _record("ok"), [BROKEN], True, "", id="not-caught-ok"),
        pytest.param(
            MISSED_FAILED,
            _record("failed", "scenario_error", "bad zip"),
            [BROKEN],
            True,
            "",
            id="not-caught-failed-unnamed",
        ),
        pytest.param(
            MISSED_FAILED,
            _record("ok"),
            [BROKEN],
            True,
            "not caught (ok), the matrix says not caught (scenario_error): ok, ''",
            id="not-caught-failed-run-ok",
        ),
        pytest.param(
            MISSED_FAILED,
            _record("failed", "io_error", "bad zip"),
            [BROKEN],
            True,
            "not caught (io_error), the matrix says not caught (scenario_error): "
            "failed, 'bad zip'",
            id="not-caught-wrong-kind",
        ),
        pytest.param(
            MISSED_OK,
            _record("failed", "scenario_error", "bad zip"),
            [BROKEN],
            True,
            "not caught (scenario_error), the matrix says not caught (ok): failed, "
            "'bad zip'",
            id="not-caught-ok-run-failed",
        ),
        pytest.param(
            MISSED_FAILED,
            _record("failed", "scenario_error", f"{BROKEN} is gone"),
            [BROKEN],
            True,
            "caught (scenario_error), the matrix says not caught (scenario_error): "
            "failed, '/t/d0/f0 is gone'",
            id="not-caught-cell-caught",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", "/t/d00/f0 differs"),
            [BROKEN],
            True,
            "not caught (verify_mismatch), the matrix says caught (verify_mismatch): "
            "failed, '/t/d00/f0 differs'",
            id="caught-cell-longer-directory-name",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", "/t/d0/f1 differs"),
            [BROKEN],
            True,
            "not caught (verify_mismatch), the matrix says caught (verify_mismatch): "
            "failed, '/t/d0/f1 differs'",
            id="sibling-file-names-no-path",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", "'/t/d0/f0': torn"),
            [BROKEN],
            True,
            "",
            id="caught-cell-quoted-path",
        ),
        pytest.param(
            CAUGHT,
            _record("skipped", "missing_dependency", "torch"),
            [],
            True,
            "the run was skipped (missing_dependency), so this host cannot run it",
            id="skipped-before-any-fault",
        ),
        pytest.param(
            CAUGHT,
            _record("ok"),
            [],
            True,
            "the fault broke 0 paths, so its cell is n/a",
            id="never-fired",
        ),
        pytest.param(
            CAUGHT,
            None,
            [BROKEN],
            True,
            "the run wrote no single record",
            id="no-record",
        ),
        pytest.param(
            NotApplicable(outcome="n/a", reason="r"),
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [BROKEN],
            True,
            "caught (verify_mismatch), the matrix says n/a: failed, '/t/d0/f0 differs'",
            id="not-applicable-cell-caught",
        ),
        pytest.param(
            NotApplicable(outcome="n/a", reason="r"),
            _record("ok"),
            [BROKEN],
            True,
            "",
            id="not-applicable-cell-ends-ok",
        ),
        pytest.param(
            NotApplicable(outcome="n/a", reason="r"),
            _record("failed", "scenario_error", "x"),
            [],
            False,
            "",
            id="not-applicable-cell-broke-nothing",
        ),
        pytest.param(
            Caught(outcome="caught", kind=ErrorKind.SCENARIO_ERROR),
            _record("failed", "scenario_error", "open of /t/d0/f0/x raised ENOTDIR"),
            [BROKEN],
            True,
            "",
            id="path-under-the-broken-one-names-it",
        ),
        pytest.param(
            MISSED_OK,
            _record("ok"),
            [BROKEN],
            False,
            "nothing read /t/d0/f0 after the fault, so the run cannot show whether a "
            "check catches it",
            id="ok-run-that-read-nothing",
        ),
        pytest.param(
            MISSED_FAILED,
            _record("failed", "scenario_error", "bad zip"),
            [BROKEN],
            False,
            "",
            id="failed-run-met-the-fault",
        ),
    ],
)
def test_verdict(
    cell: Cell | None,
    record: dict[str, Any] | None,
    broken: list[str],
    read: bool,
    problem: str,
) -> None:
    assert verdict(cell, record, broken, read) == problem


NFS = "/t/d0/.nfs000000000001"


@pytest.mark.parametrize(
    ("record", "output", "problem"),
    [
        pytest.param(_record("ok"), "", "", id="ok"),
        pytest.param(
            _record("failed", "verify_mismatch", f"{NFS} is not in the tree manifest"),
            "",
            "",
            id="named-mismatch",
        ),
        pytest.param(
            _record("failed", "scenario_error", "unexpected entries: 1, first .nfs"),
            "",
            "the run failed without naming .nfs000000000001: 'unexpected entries: "
            "1, first .nfs'",
            id="unnamed",
        ),
        pytest.param(
            _record("failed", "internal", f"NestedSpanError: {NFS}"),
            "",
            f"the run ended internal on .nfs000000000001: 'NestedSpanError: {NFS}'",
            id="internal",
        ),
        pytest.param(
            _record("failed", "scenario_error", f"[Errno 39] {NFS}"),
            "Traceback (most recent call last):\n  File ...\nOSError: ...",
            "a rank met an exception that nothing handled, as its traceback shows",
            id="unhandled",
        ),
    ],
)
def test_foreign_end(record: dict[str, Any], output: str, problem: str) -> None:
    """A run that met a name it did not make ends ok or fails on a check that names
    it, never with kind internal or with an exception that nothing handled."""
    assert fault_matrix.foreign_end(record, output) == problem


def test_a_foreign_entry_run_that_matches_its_cell_still_needs_a_handled_end() -> None:
    """A `foreign_entry` run whose status and kind match its cell still fails when
    a rank met an exception that nothing handled, and any other fault's run with
    the same end passes."""
    record = _record("failed", "scenario_error", "d0 holds .nfs000000000001")
    run = fault_matrix._Run(
        1.0, record, 4, "Traceback (most recent call last):\n", [NFS], True, False, []
    )
    for fault, problem in [
        (
            "foreign_entry",
            "a rank met an exception that nothing handled, as its traceback shows",
        ),
        ("deleted", ""),
    ]:
        got = fault_matrix._problem("x", fault, MISSED_FAILED, run, None)
        assert got.partition(":")[0] == problem


@pytest.mark.parametrize(
    ("met", "problem"),
    [
        pytest.param(False, "", id="bytes-read"),
        pytest.param(
            True,
            "the run met the fault at /t/d0/f0, so its cell cannot be n/a",
            id="entry",
        ),
    ],
)
def test_not_applicable_cell_that_read_its_fault_and_ended_ok(
    met: bool, problem: str
) -> None:
    """An `n/a` cell whose run read the broken path and ended ok stays `n/a` when
    the read may have met only other bytes of the file, and fails, saying so, when
    the run met what the fault changed, a directory entry or a broken call."""
    cell = NotApplicable(outcome="n/a", reason="r")
    assert verdict(cell, _record("ok"), [BROKEN], True, "", met) == problem


COUNTED = Counted(outcome="counted", reason="r")
ABSORBED = Absorbed(outcome="absorbed")
WITNESS = f"reader r1 board b0 round 0: stat of {BROKEN} raised ESTALE"


@pytest.mark.parametrize(
    ("cell", "record", "witnesses", "problem"),
    [
        pytest.param(COUNTED, _record("ok"), [WITNESS], "", id="counted"),
        pytest.param(
            COUNTED,
            _record("ok"),
            ["reader r1 board b0 round 0: stat of /t/d0/f00 raised ESTALE"],
            "not caught (ok), the matrix says counted (ok): ok, ''",
            id="witness-names-another-path",
        ),
        pytest.param(
            COUNTED,
            _record("ok"),
            [],
            "not caught (ok), the matrix says counted (ok): ok, ''",
            id="no-witness",
        ),
        pytest.param(
            COUNTED,
            _record("failed", "scenario_error", f"{BROKEN} raised ESTALE"),
            [WITNESS],
            "caught (scenario_error), the matrix says counted (ok): failed, "
            "'/t/d0/f0 raised ESTALE'",
            id="counted-cell-caught",
        ),
        pytest.param(
            MISSED_OK,
            _record("ok"),
            [WITNESS],
            "counted (ok), the matrix says not caught (ok): ok, ''",
            id="not-caught-cell-counted",
        ),
    ],
)
def test_verdict_counts_a_fault_its_witness_names(
    cell: Cell, record: dict[str, Any], witnesses: list[str], problem: str
) -> None:
    """An ok run counts its fault only when a `fault_first` witness names the broken
    path whole, so a stale `not caught (ok)` cell cannot hide a counted end."""
    assert verdict(cell, record, [BROKEN], True, witnesses=witnesses) == problem


@pytest.mark.parametrize(
    ("fault", "cell"),
    [
        pytest.param("estale", COUNTED, id="judged"),
        pytest.param("rename_lost", MISSED_OK, id="not-judged"),
    ],
)
def test_only_a_judged_fault_is_counted(fault: str, cell: Cell) -> None:
    """A witness that names the broken path counts a `judged` fault, which a check
    counted while it judged every read of the clean run, and shows nothing about
    any other fault."""
    clean = _checked({"a": (5, {})})
    record = _checked({"a": (5, {"stat ESTALE": 1})})
    run = fault_matrix._Run(1.0, record, 0, "", [BROKEN], True, False, [WITNESS])
    assert fault_matrix._problem("x", fault, cell, run, clean) == ""


def _judged(
    status: str, violations: int = 0, timed_out: int = 0, checked: int = 6
) -> dict[str, Any]:
    check = {
        "property": "close_to_open",
        "checked": checked,
        "violations": violations,
        "timed_out": timed_out,
    }
    return {**_record(status), "semantics": [check]}


@pytest.mark.parametrize(
    ("record", "clean", "broken", "problem"),
    [
        pytest.param(_judged("ok"), _judged("ok"), [BROKEN], "", id="absorbed"),
        pytest.param(
            _judged("ok", 1), _judged("ok", 1), [BROKEN], "", id="clean-run-violation"
        ),
        pytest.param(
            _record("failed", "verify_mismatch", "x"),
            _judged("ok"),
            [BROKEN],
            "absorbed means ok, the run ended failed: 'x'",
            id="failed",
        ),
        pytest.param(
            _judged("ok", 1),
            _judged("ok"),
            [BROKEN],
            "absorbed means no new violation, close_to_open has violations 1, the "
            "clean run 0",
            id="new-violation",
        ),
        pytest.param(
            _judged("ok", 0, 2),
            _judged("ok"),
            [BROKEN],
            "absorbed means no new violation, close_to_open has timed out 2, the "
            "clean run 0",
            id="new-timeout",
        ),
        pytest.param(
            _judged("ok", 1),
            _record("ok"),
            [BROKEN],
            "absorbed means no new violation, close_to_open has violations 1, the "
            "clean run 0",
            id="check-the-clean-run-lacks",
        ),
        pytest.param(
            _judged("ok", checked=5),
            _judged("ok"),
            [BROKEN],
            "absorbed means every check judges what the clean run did, close_to_open "
            "judged 5, the clean run 6",
            id="fewer-reads-judged",
        ),
        pytest.param(
            _record("ok"),
            _judged("ok"),
            [BROKEN],
            "absorbed means every check judges what the clean run did, close_to_open "
            "is missing, the clean run judged 6",
            id="check-missing",
        ),
        pytest.param(
            _judged("ok"),
            _judged("ok"),
            [],
            "the fault broke 0 paths, so its cell is n/a",
            id="fired-on-no-call",
        ),
    ],
)
def test_absorbed_cell_ends_ok_with_no_new_violation(
    record: dict[str, Any], clean: dict[str, Any], broken: list[str], problem: str
) -> None:
    """An `absorbed` cell's run ends ok after its fault broke a call, no check
    holds more violations or timeouts than in the clean run, and every check of
    the clean run judges as many reads, so a reader that gave up is not absorbed."""
    assert verdict(ABSORBED, record, broken, True, clean=clean) == problem


@pytest.mark.parametrize(
    ("checked", "problem"),
    [
        (1, ""),
        (
            0,
            (
                "absorbed means every check judges what the clean run did, "
                "close_to_open judged 0, the clean run 6"
            ),
        ),
    ],
)
def test_absorbed_timed_check_needs_only_one_read(checked: int, problem: str) -> None:
    """A check that `Place.timed` names, whose count the ranks' interleaving sets,
    needs only one judged read for an `absorbed` cell when the clean run judged
    any."""
    record = _judged("ok", checked=checked)
    clean = _judged("ok")
    timed = ("close_to_open",)
    assert (
        verdict(ABSORBED, record, [BROKEN], True, clean=clean, timed=timed) == problem
    )


@pytest.mark.parametrize(
    ("violations", "timed_out", "problem"),
    [
        (3, 0, ""),
        (
            1,
            2,
            (
                "absorbed means no new violation, close_to_open has timed out 2, "
                "the clean run 0"
            ),
        ),
    ],
)
def test_absorbed_timed_check_may_hold_more_violations(
    violations: int, timed_out: int, problem: str
) -> None:
    """A check that `Place.timed` names may hold more violations in an `absorbed`
    cell's run than in the clean run, since the interleaving that sets its reads
    also sets how many of them an in-place rewrite tears, but no more timeouts."""
    record = _judged("ok", violations, timed_out)
    clean = _judged("ok", 1)
    timed = ("close_to_open",)
    assert (
        verdict(ABSORBED, record, [BROKEN], True, clean=clean, timed=timed) == problem
    )


@pytest.mark.parametrize(
    ("timed", "checked", "problem"),
    [
        pytest.param(
            (),
            5,
            "absorbed means every check judges what the clean run did, close_to_open "
            "judged 5, the clean run 6",
            id="fewer-reads-judged",
        ),
        pytest.param(("close_to_open",), 1, "", id="timed-check"),
    ],
)
def test_absorbed_run_is_judged_against_the_clean_run(
    monkeypatch: pytest.MonkeyPatch, timed: tuple[str, ...], checked: int, problem: str
) -> None:
    """The tool judges an `absorbed` cell's run against the benchmark's clean record
    and the checks its `Place.timed` names, so a reader that judged fewer reads
    than the clean run is not absorbed, unless its check is timed."""
    monkeypatch.setitem(fault_matrix.PLACES, "x", fault_matrix.Place(timed=timed))
    record = _judged("ok", checked=checked)
    run = fault_matrix._Run(1.0, record, 0, "", [BROKEN], True, False, [])
    clean = _judged("ok")
    assert fault_matrix._problem("x", "short_read", ABSORBED, run, clean) == problem


def test_absorbed_reasons_name_the_retried_read() -> None:
    """Each `absorbed` cell of an absorbable fault names, in backticks, the file
    whose read the benchmark makes again, or for `short_transfer` the call that
    it cut, whose rest the benchmark moves with more calls."""
    absorbable = {
        name
        for name, fault in fault_matrix.FAULTS.items()
        if isinstance(fault, fault_matrix.CallFault) and fault.absorbable
    }
    reasons = {
        f"{name}/{fault}": cell.reason or ""
        for name, cells in fault_matrix.load().items()
        if not isinstance(cells, Elsewhere)
        for fault, cell in cells.items()
        if isinstance(cell, Absorbed) and fault in absorbable
    }
    cut = {k: r for k, r in reasons.items() if k.endswith("/short_transfer")}
    retried = {k: r for k, r in reasons.items() if k not in cut}
    assert sorted(retried) == [
        "coord.pingpong/stale_read",
        "coord.replace/stale_read",
        "coord.replace@keep_versions/stale_read",
        "coord.visibility/enoent_once",
        "swarm.publish/enoent_once",
        "swarm.publish@blob/enoent_once",
        "swarm.publish@wide/enoent_once",
    ]
    assert {k: r for k, r in retried.items() if "again" not in r or "`" not in r} == {}
    assert {
        k: r
        for k, r in cut.items()
        if not r.startswith(("The first cut call is", "`PLACES` runs the fault"))
        or ("reads on until" not in r and "writes the rest" not in r)
    } == {}


@pytest.mark.parametrize(
    ("read", "unseen", "problem"),
    [
        pytest.param(True, "", "", id="read"),
        pytest.param(
            False,
            "",
            f"nothing read {BROKEN} after the fault, so the run cannot show that a "
            "reader absorbs it",
            id="unread",
        ),
        pytest.param(
            False,
            f"nothing read {BROKEN} before it was rewritten",
            f"nothing read {BROKEN} before it was rewritten, so the run cannot show "
            "that a reader absorbs it",
            id="rewritten",
        ),
    ],
)
def test_absorbed_run_must_read_what_the_fault_broke(
    read: bool, unseen: str, problem: str
) -> None:
    """An `absorbed` cell's run ends ok and must also have read the broken path, so
    a `foreign_entry` that no listing met is never absorbed."""
    cell = Absorbed(outcome="absorbed", reason="r")
    got = verdict(cell, _record("ok"), [BROKEN], read, unseen, met=read)
    assert got == problem


def test_absorbed_foreign_entries_name_the_listing() -> None:
    """Each `absorbed` cell of `foreign_entry` names the listing that passes over
    the planted name by its own name, after which every check judges what the
    clean run did."""
    reasons = {
        name: cells["foreign_entry"].reason or ""
        for name, cells in fault_matrix.load().items()
        if not isinstance(cells, Elsewhere)
        and isinstance(cells["foreign_entry"], Absorbed)
    }
    assert sorted(reasons) == [
        "agent.session",
        "agent.session@cleanup_count",
        "agent.session@git_worktree",
        "agent.session@inplace",
        "agent.session@readdir",
        "checkpoint.dcp_save",
        "checkpoint.dcp_save@writers",
        "data.read",
        "swarm.eventlog",
        "swarm.state",
        "swarm.state@key_dirs",
        "workflow.git_clone",
    ]
    assert {k: r for k, r in reasons.items() if "list" not in r} == {}


def test_grade_says_how_each_cell_detects_its_fault() -> None:
    cells: list[Cell] = [
        CAUGHT,
        COUNTED,
        ABSORBED,
        MISSED_FAILED,
        MISSED_OK,
        NotApplicable(outcome="n/a", reason="r"),
    ]
    assert [fault_matrix.grade(c) for c in cells] == [
        "caught",
        "counted",
        "absorbed",
        "not attributed",
        "gap",
        "n/a",
    ]


def test_agent_family_lists_every_gap_and_unattributed_failure() -> None:
    """Each cell of an agent, swarm, or coord row that detects nothing (`gap`) or
    fails without naming the broken path (`not attributed`) is listed here, so a
    change that adds one must edit this list."""
    holes = {
        (name, fault): fault_matrix.grade(cell)
        for name, cells in fault_matrix.load().items()
        if not isinstance(cells, Elsewhere)
        and smoke.scenario_of(name).partition(".")[0] in ("agent", "swarm", "coord")
        for fault, cell in cells.items()
        if fault_matrix.grade(cell) in ("gap", "not attributed")
    }
    assert holes == {
        **{
            (f"agent.session{mode}", "dir_to_file"): "not attributed"
            for mode in ("", "@cleanup_count", "@inplace", "@readdir")
        },
        ("coord.claim", "foreign_entry"): "not attributed",
        ("coord.lock", "failed_removal"): "not attributed",
        ("coord.lock@excl_file", "failed_removal"): "not attributed",
        ("swarm.board@copyfile", "corrupt_byte"): "gap",
        ("swarm.board@copyfile", "truncate"): "gap",
        ("swarm.board@copyfile", "lost_write"): "gap",
        ("swarm.checkout", "foreign_entry"): "not attributed",
        ("swarm.eventlog", "rename_twice"): "gap",
        ("swarm.publish", "failed_removal"): "not attributed",
        ("swarm.publish@blob", "corrupt_byte"): "not attributed",
        ("swarm.publish@blob", "truncate"): "not attributed",
        ("swarm.publish@blob", "lost_write"): "not attributed",
        ("swarm.publish@blob", "other_file"): "not attributed",
        ("swarm.publish@wide", "failed_removal"): "not attributed",
    }


def test_witnesses_come_from_raw_side_files(tmp_path: Path) -> None:
    """Only the `raw` side files are read, each for the values of its
    `fault_first`, and a raw doc without one adds nothing."""
    raw = {
        "estale": 1,
        "faults": {"stat ESTALE": 1},
        "fault_first": {"stat ESTALE": WITNESS},
    }
    (tmp_path / "run-swarm").mkdir()
    (tmp_path / "run-swarm" / "r1-visibility.json").write_text(json.dumps(raw))
    (tmp_path / "run-swarm" / "r1-race.json").write_text(json.dumps({"estale": 0}))
    record = {
        "side_files": [
            {"path": "run.ranks.json.gz", "kind": "ranks", "sha256": "0" * 64},
            {"path": "run-swarm/r1-visibility.json", "kind": "raw", "sha256": "0" * 64},
            {"path": "run-swarm/r1-race.json", "kind": "raw", "sha256": "0" * 64},
        ]
    }
    assert fault_matrix._witnesses(record, tmp_path) == [WITNESS]


def test_verdict_names_a_fault_rewritten_before_any_read() -> None:
    """An ok run whose broken path was rewritten before any rank read it shows
    nothing about a check, and the problem says so."""
    assert verdict(
        MISSED_OK,
        _record("ok"),
        [BROKEN],
        False,
        f"nothing read {BROKEN} before it was rewritten",
    ) == (
        "nothing read /t/d0/f0 before it was rewritten, so the run cannot show "
        "whether a check catches it"
    )


def _checked(checks: dict[str, tuple[int, dict[str, int]]]) -> dict[str, Any]:
    semantics = [
        {"property": p, "checked": n, "faults": faults}
        for p, (n, faults) in checks.items()
    ]
    return {"status": "ok", "error": None, "semantics": semantics}


@pytest.mark.parametrize(
    ("run", "judged"),
    [
        pytest.param(
            {"a": (5, {"stat ESTALE": 1}), "b": (3, {})}, True, id="poll-goes-on"
        ),
        pytest.param(
            {"a": (6, {"stat ESTALE": 1}), "b": (4, {})}, True, id="more-reads"
        ),
        pytest.param(
            {"a": (4, {"open ESTALE": 1}), "b": (3, {})}, False, id="one-read-lost"
        ),
        pytest.param(
            {"a": (2, {"open ESTALE": 1}), "b": (3, {})}, False, id="reads-lost"
        ),
        pytest.param({"a": (5, {}), "b": (3, {})}, False, id="no-fault-counted"),
        pytest.param({"c": (5, {"stat ESTALE": 1})}, False, id="other-check"),
        pytest.param(
            {"a": (5, {"stat ESTALE": 1}), "b": (2, {"stat ESTALE": 1})},
            False,
            id="second-check-lost-one",
        ),
        pytest.param(
            {"a": (5, {"stat ESTALE": 1}), "b": (2, {})}, False, id="other-check-moves"
        ),
        pytest.param({"a": (5, {"stat ESTALE": 1})}, False, id="other-check-gone"),
        pytest.param(
            {"a": (5, {"stat ESTALE": 1}), "b": (0, {})}, False, id="other-check-empty"
        ),
        pytest.param(
            {"a": (5, {"stat ENOENT": 1}), "b": (3, {})}, False, id="other-errno"
        ),
        pytest.param(
            {"a": (5, {"stat ESTALE": 1}), "b": (3, {"open ENOENT": 1})},
            True,
            id="other-errno-elsewhere",
        ),
    ],
)
def test_judged_fault_needs_the_fault_in_a_check(
    run: dict[str, tuple[int, dict[str, int]]], judged: bool
) -> None:
    """A run that met `estale` must count an ESTALE in a check's `faults`, and
    every check of the clean run, 5 reads of `a` and 3 of `b`, must be in the run
    and judge at least its reads, so a reader that drops the read that met the
    fault fails, and so does a run that the fault cost a check the error does not
    show in. A check that counts only another errno shows nothing about the
    planted one."""
    clean = _checked({"a": (5, {}), "b": (3, {})})
    assert fault_matrix.judged_fault(_checked(run), clean, "ESTALE") == judged


@pytest.mark.parametrize(
    ("b", "judged"),
    [
        pytest.param((1, {}), True, id="timed-check-judged-one"),
        pytest.param((0, {}), False, id="timed-check-empty"),
        pytest.param(None, False, id="timed-check-gone"),
    ],
)
def test_a_timed_check_needs_only_one_read(
    b: tuple[int, dict[str, int]] | None, judged: bool
) -> None:
    """A check that `timed` names, here `b` with 3 reads in the clean run, sets its
    count by the interleaving of the ranks, so fewer reads than the clean run's
    pass while none, or no such check, fails. `a` keeps its full count."""
    clean = _checked({"a": (5, {}), "b": (3, {})})
    run = _checked({"a": (5, {"stat ESTALE": 1}), **({} if b is None else {"b": b})})
    shorted = _checked({"a": (4, {"stat ESTALE": 1}), "b": (3, {})})
    assert (
        fault_matrix.judged_fault(run, clean, "ESTALE", ("b",)),
        fault_matrix.judged_fault(shorted, clean, "ESTALE", ("b",)),
    ) == (judged, False)


@pytest.mark.parametrize(
    ("n", "problem"),
    [
        pytest.param(
            5,
            "no check counted the fault in its faults, or one that did judged fewer "
            "reads than the clean run, so the run cannot show whether a check catches it",
            id="race-reads-dropped",
        ),
        pytest.param(6, "", id="one-race-read"),
    ],
)
def test_held_board_estale_keeps_a_race_read(n: int, problem: str) -> None:
    """After a clean run whose `write_visible` judged 7 against
    `visible_within_timeout`'s 5, an `estale` run of `swarm.board@held` counts its
    fault only when `write_visible` judges more than 5."""
    clean = _checked({"write_visible": (7, {}), "visible_within_timeout": (5, {})})
    record = _checked(
        {
            "write_visible": (n, {"stat ESTALE": 1}),
            "visible_within_timeout": (5, {"stat ESTALE": 1}),
        }
    )
    run = fault_matrix._Run(1.0, record, 0, "", [BROKEN], True, False, [WITNESS])
    assert fault_matrix._problem("swarm.board@held", "estale", COUNTED, run, clean) == (
        problem
    )


def _state_run(no_estale: int, close_to_open: int, links: int) -> dict[str, Any]:
    checks = {
        "no_estale": no_estale,
        "close_to_open": close_to_open,
        "link_exclusive": links,
    }
    semantics = [
        {"property": p, "checked": n, "violations": 0, "timed_out": 0, "faults": {}}
        for p, n in checks.items()
    ]
    return {"status": "ok", "error": None, "semantics": semantics}


@pytest.mark.parametrize(
    ("run", "problem"),
    [
        pytest.param((42, 42, 40), "", id="lost-two-fewer-races"),
        pytest.param(
            (42, 42, 39),
            "absorbed means every check judges what the clean run did, "
            "link_exclusive judged 39, the clean run 40",
            id="one-link-fewer",
        ),
    ],
)
def test_state_link_reads_follow_the_races(
    run: tuple[int, int, int], problem: str
) -> None:
    """A swarm.state link that loses its race to another rank's link reads the key
    again, so the reads that no_estale and close_to_open judge follow how the
    ranks interleave, and an absorbed run that lost fewer races than its clean
    run still passes. link_exclusive judges one link per op, so a run with one
    link fewer still fails."""
    clean = _state_run(44, 44, 40)
    timed = fault_matrix.PLACES["swarm.state"].timed
    absorbed = Absorbed(outcome="absorbed", reason="r")
    got = verdict(
        absorbed, _state_run(*run), [BROKEN], True, met=True, clean=clean, timed=timed
    )
    assert got == problem


def test_swarm_board_times_every_race_property() -> None:
    """The matrix treats each publish mode's race property and the held writer's
    race property as timed."""
    _, held_race = _properties(
        BoardParams(publish="append", writer_fd="held", placement="same_node")
    )
    expected = set(_RACE_PROPERTY.values()) | {held_race}
    assert sorted(fault_matrix.PLACES["swarm.board"].timed) == sorted(expected)


def _expected(cell: Caught | Counted | Absorbed | NotCaught) -> dict[str, Any]:
    if isinstance(cell, Caught):
        return _record("failed", cell.kind.value, f"{BROKEN} differs")
    if isinstance(cell, NotCaught) and cell.kind is not None:
        return _record("failed", cell.kind.value, "no path")
    return _record("ok")


def _other_ends(cell: Caught | Counted | Absorbed | NotCaught) -> list[dict[str, Any]]:
    """Every end but the one `cell` expects: ok, each other error kind with and
    without the path, the expected kind with the path flipped, and skipped."""
    want = _expected(cell)
    ends = [_record("ok"), _record("skipped", "missing_dependency", "torch")]
    for kind in ErrorKind:
        ends += [
            _record("failed", kind.value, f"{BROKEN} differs"),
            _record("failed", kind.value, "no path"),
        ]
    return [end for end in ends if end != want]


def test_every_checked_in_cell_rejects_every_other_end() -> None:
    """Each cell of the checked-in matrix accepts exactly the end it names. A run
    that ends ok, fails with another kind, or names the path where the cell says it
    does not, fails the cell. A `counted` cell's runs have a witness that names the
    path, and the others' have none."""

    def problem(
        cell: Caught | Counted | Absorbed | NotCaught, end: dict[str, Any]
    ) -> str:
        witnesses = [WITNESS] if isinstance(cell, Counted) else []
        return verdict(cell, end, [BROKEN], True, witnesses=witnesses)

    accepted = {
        f"{name}/{fault}": [
            end for end in _other_ends(cell) if problem(cell, end) == ""
        ]
        for name, cells in fault_matrix.load().items()
        if not isinstance(cells, Elsewhere)
        for fault, cell in cells.items()
        if not isinstance(cell, NotApplicable)
        if problem(cell, _expected(cell)) == ""
    }
    run_cells = {
        f"{name}/{fault}"
        for name, cells in fault_matrix.load().items()
        if not isinstance(cells, Elsewhere)
        for fault, cell in cells.items()
        if not isinstance(cell, NotApplicable)
    }
    assert sorted(run_cells - accepted.keys()) == []
    assert {k: v for k, v in accepted.items() if v} == {}


def test_checked_in_not_caught_cells_pin_their_end() -> None:
    ends = {
        f"{name}/{fault}": (cell.status, cell.kind and cell.kind.value)
        for name, cells in fault_matrix.load().items()
        if not isinstance(cells, Elsewhere)
        for fault, cell in cells.items()
        if isinstance(cell, NotCaught)
    }
    assert {k: v for k, v in ends.items() if k.startswith("checkpoint.")} == {
        **{
            f"checkpoint.{bench}/corrupt_byte": ("failed", "verify_mismatch")
            for bench in ("dcp_save", "dcp_save@writers")
        },
    }


def test_not_applicable_cells_of_stored_faults_never_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A benchmark whose cells are all `n/a` runs its clean run and the cells of
    the call faults and of the stored faults in directory entries, which here
    break nothing, but none of the stored faults in file bytes, and a `Elsewhere`
    one runs nothing."""
    runs: list[tuple[str, str | None]] = []

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        runs.append((name, env.get(fault_matrix.FAULT_ENV)))
        return {"status": "ok", "error": None}, 0, ""

    na = {f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS}
    monkeypatch.setattr(
        fault_matrix,
        "load",
        lambda: {"data.write": na, "x": Elsewhere(tests=[], reason="r")},
    )
    monkeypatch.setattr(smoke, "run", run)
    assert fault_matrix.main(["--out", str(tmp_path)]) == 0
    assert sorted(runs, key=str) == [
        ("data.write", "deleted"),
        ("data.write", "dir_to_file"),
        ("data.write", "eio"),
        ("data.write", "enoent_once"),
        ("data.write", "estale"),
        ("data.write", "failed_removal"),
        ("data.write", "foreign_entry"),
        ("data.write", "lost_load"),
        ("data.write", "rename_lost"),
        ("data.write", "rename_twice"),
        ("data.write", "short_read"),
        ("data.write", "short_transfer"),
        ("data.write", "slow_call"),
        ("data.write", "stale_read"),
        ("data.write", None),
    ]
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "data.write: 0 caught, 0 counted, 0 absorbed, 0 not attributed, 0 gaps, 18 n/a",
        "fault_matrix: 0 runs failed",
    ]


def test_tally_line_counts_each_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line after a benchmark's runs counts its cells by `grade`, whatever its
    runs ended with. Each grade has its own count, so no two can trade places."""
    grades: list[tuple[Cell, list[str]]] = [
        (CAUGHT, ["corrupt_byte", "deleted", "dir_to_file", "rename_twice"]),
        (COUNTED, ["estale"]),
        (ABSORBED, ["short_read", "slow_call", "stale_read", "enoent_once", "eio"]),
        (MISSED_FAILED, ["truncate", "other_file"]),
        (MISSED_OK, ["lost_write", "rename_lost", "lost_load"]),
    ]
    cells = {fault: cell for cell, faults in grades for fault in faults}
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(
        smoke, "run", lambda *args: ({"status": "ok", "error": None}, 0, "")
    )
    fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"])
    assert (
        "data.write: 4 caught, 1 counted, 5 absorbed, 2 not attributed, 3 gaps, "
        "0 n/a" in capsys.readouterr().out.splitlines()
    )


def test_jobs_runs_that_many_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With `--jobs 2` the clean run and the first fault run of one benchmark
    overlap: each waits at a two-party barrier that a one-at-a-time loop never
    fills."""
    barrier = threading.Barrier(2, timeout=HANG_S)

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        if env.get(fault_matrix.FAULT_ENV) in (None, "deleted"):
            barrier.wait()
        return {"status": "ok", "error": None}, 0, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    assert fault_matrix.main(["--out", str(tmp_path), "--jobs", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in lines[:2]] == [
        ["data.write", "clean"],
        ["data.write", "deleted"],
    ]
    assert lines[-1] == "fault_matrix: 0 runs failed"


@pytest.mark.skipif(sys.platform != "linux", reason="CPU affinity is Linux only")
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param([], 4, id="affinity"),
        pytest.param(["--jobs", "2"], 2, id="explicit"),
    ],
)
def test_jobs_defaults_to_cpu_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], expected: int
) -> None:
    """The tool runs one run at a time per CPU this process may run on, not per CPU
    of the host, unless `--jobs` sets the count."""
    sizes: list[int] = []

    def pool(workers: int) -> ThreadPoolExecutor:
        sizes.append(workers)
        return ThreadPoolExecutor(workers)

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {48, 49, 50, 51})
    monkeypatch.setattr(os, "cpu_count", lambda: 184)
    monkeypatch.setattr(fault_matrix, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": {}})
    monkeypatch.setattr(
        smoke, "run", lambda *args: ({"status": "ok", "error": None}, 0, "")
    )
    assert fault_matrix.main(["--out", str(tmp_path), *options]) == 0
    assert sizes == [expected]


WRONG_EXIT = "prism launch exited {}, where the record's end gives exit {}"


@pytest.mark.parametrize(
    ("fault", "code", "problem"),
    [
        (None, 0, "ok"),
        (None, 4, WRONG_EXIT.format(4, 0)),
        ("estale", 4, "ok"),
        ("estale", 0, WRONG_EXIT.format(0, 4)),
    ],
)
def test_a_run_ends_with_the_launch_exit_its_record_gives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | None,
    code: int,
    problem: str,
) -> None:
    """A run whose record ends as its cell says still fails when `prism launch`
    exits with another code than that end gives, as when a rank fails after rank 0
    wrote its record."""

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        if fault_matrix.FAULT_ENV not in env:
            return {"status": "ok", "error": None}, 0 if fault else code, ""
        if env[fault_matrix.FAULT_ENV] != fault:
            return {"status": "ok", "error": None}, 0, ""
        Path(env[fault_matrix.LOG_ENV]).write_text(f"{target}/f0\n")
        error = {"kind": "io_error", "message": "read: ESTALE"}
        return {"status": "failed", "error": error}, code, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    if fault is not None:
        cells[fault] = NotCaught(
            outcome="not_caught", status="failed", kind=ErrorKind.IO_ERROR, reason="r"
        )
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    failed = int(problem != "ok")
    assert fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"]) == failed
    rows = {
        row.split()[1]: row.split(maxsplit=4)[4]
        for row in capsys.readouterr().out.splitlines()
        if row.startswith("data.write ")
    }
    assert rows[fault or "clean"] == problem


def test_a_run_line_says_its_record_kept_the_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose record holds `failed_phase` prints `failed_phase kept` before its
    problem, and a run whose record holds none prints nothing there."""

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        if env.get(fault_matrix.FAULT_ENV) != "estale":
            return {"status": "ok", "error": None, "failed_phase": None}, 0, ""
        Path(env[fault_matrix.LOG_ENV]).write_text(f"{target}/f0\n")
        error = {"kind": "io_error", "message": "read: ESTALE"}
        failed = {"name": "write"}
        return {"status": "failed", "error": error, "failed_phase": failed}, 4, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    cells["estale"] = NotCaught(
        outcome="not_caught", status="failed", kind=ErrorKind.IO_ERROR, reason="r"
    )
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    assert fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"]) == 0
    rows = {
        row.split()[1]: row.split(maxsplit=4)[4]
        for row in capsys.readouterr().out.splitlines()
        if row.startswith("data.write ")
    }
    assert (rows["clean"], rows["estale"], rows["eio"]) == (
        "ok",
        "failed_phase kept ok",
        "ok",
    )


@pytest.fixture
def restored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo, after the test, the patches a hold or a call fault puts on `os`,
    `open`, and `io.open`."""
    for name in (
        *("open", "stat", "lstat", "rename", "replace", "link", "unlink", "remove"),
        *("read", "readv", "pread"),
    ):
        monkeypatch.setattr(os, name, getattr(os, name))
    monkeypatch.setattr(os, "scandir", os.scandir)
    monkeypatch.setattr(os, "listdir", os.listdir)
    monkeypatch.setattr(os, "rmdir", os.rmdir)
    monkeypatch.setattr(os, "truncate", os.truncate)
    for name in ("fsync", "fdatasync", "mkdir"):
        monkeypatch.setattr(os, name, getattr(os, name))
    for name in ("read", "pread", "readv", "write", "pwrite", "writev"):
        monkeypatch.setattr(os, name, getattr(os, name))
    monkeypatch.setattr(builtins, "open", builtins.open)
    monkeypatch.setattr(io, "open", io.open)
    monkeypatch.setattr(Path, "open", Path.open)
    # Python 3.10 only: the functions that `_pathlib_through_os` points at `os`.
    if (accessor := getattr(pathlib, "_NormalAccessor", None)) is not None:
        for name, bound in list(vars(accessor).items()):
            if not name.startswith("__"):
                monkeypatch.setattr(accessor, name, bound)


@pytest.mark.skipif(
    sys.version_info >= (3, 11), reason="Path calls os at call time from Python 3.11"
)
@pytest.mark.usefixtures("restored")
def test_pathlib_calls_meet_a_patched_os_call(tmp_path: Path) -> None:
    """On Python 3.10, `pathlib._NormalAccessor` bound `os.rename` at import, so a
    patch of `os.rename`, such as a call fault's, misses `Path.rename` until
    `_pathlib_through_os` points the accessor at the `os` of call time."""
    seen: list[str] = []
    real = os.rename

    def rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        seen.append(os.fspath(dst))
        real(src, dst, *args, **kwargs)

    (tmp_path / "a").touch()
    fault_matrix._pathlib_through_os()
    os.rename = rename
    (tmp_path / "a").rename(tmp_path / "b")
    assert (seen, (tmp_path / "b").exists()) == ([str(tmp_path / "b")], True)


def _replace_in_thread(src: Path, dst: Path, order: list[str]) -> threading.Thread:
    def replace() -> None:
        os.replace(src, dst)
        order.append("replaced")

    thread = threading.Thread(target=replace)
    thread.start()
    return thread


@pytest.mark.usefixtures("restored")
def test_stored_fault_hold_lets_a_read_come_first(tmp_path: Path) -> None:
    """A phase's replace of the broken file waits until a rank reads the file, so
    the read sees the broken bytes and not the writer's new version. The hold
    waits up to `HOLD_S` and the test up to `HANG_S` for the replace, so a hold
    that a read does not end fails here, however late the host runs the test."""
    broken, new = tmp_path / "f0", tmp_path / "f0.tmp"
    broken.write_bytes(b"broken")
    new.write_bytes(b"new")
    fault_matrix._hold_rewrites(
        str(broken),
        False,
        tmp_path / "read",
        HOLD_S,
        lambda: True,
        lambda: True,
        fault_matrix._Opens(broken, False),
    )
    order: list[str] = []
    thread = _replace_in_thread(new, broken, order)
    thread.join(0.3)
    order.append("read")
    fd = os.open(broken, os.O_RDONLY)
    seen = os.read(fd, 16)
    os.close(fd)
    thread.join(HANG_S)
    assert (order, seen, broken.read_bytes()) == (
        ["read", "replaced"],
        b"broken",
        b"new",
    )


def _missing(call: Callable[[], object]) -> bool:
    try:
        call()
    except FileNotFoundError:
        return True
    return False


@pytest.mark.usefixtures("restored")
def test_enoent_once_breaks_a_file_that_appears_after_its_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A receipt that a rename puts in place after the fault checks whether it
    exists, and before the open, still meets ENOENT, and the fd that open made is
    closed, so an evaluator that polls without a pause cannot step past the
    fault."""
    receipt = tmp_path / "MANIFEST"
    real_lstat = os.lstat

    def lstat_then_publish(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        try:
            return real_lstat(path, *args, **kwargs)
        finally:
            receipt.write_bytes(b"receipt")

    hits: list[tuple[str, str]] = []

    def hit(path: str, call: str) -> bool:
        if path != str(receipt) or hits:
            return False
        hits.append((path, call))
        return True

    fds = held()
    monkeypatch.setattr(os, "lstat", lstat_then_publish)
    fault_matrix._lookup_fails(errno.ENOENT, lists=False)(hit, lambda path, call: None)
    missing = _missing(lambda: os.open(receipt, os.O_RDONLY))
    assert (missing, hits, held() - fds) == (True, [(str(receipt), "open")], set())


_READS: dict[str, tuple[Any, str, Callable[[Path], bool]]] = {
    "os.open": (os, "open", lambda f: _missing(lambda: os.close(os.open(f, 0)))),
    "open": (builtins, "open", lambda f: _missing(lambda: open(f, "rb").close())),
    "os.stat": (os, "stat", lambda f: _missing(lambda: os.stat(f))),
    "os.lstat": (os, "lstat", lambda f: _missing(lambda: os.lstat(f))),
    "os.listdir": (os, "listdir", lambda f: f.name not in os.listdir(f.parent)),
}


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("call", sorted(_READS))
def test_a_deleted_file_reads_missing_before_the_hold_lets_a_replace_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    """A read of a deleted file, by an open, a stat, or a listing of its
    directory, ends the hold only once its call has returned, so a writer's
    replace cannot land between the hold counting the read and the call, and the
    call finds the file missing. The call under the hold starts the replace and
    gives it 0.3 s to land first, as a reader that the host preempts there
    does. The hold waits up to `HOLD_S` and the test up to `HANG_S` for the
    replace."""
    module, name, finds_missing = _READS[call]
    broken, new = tmp_path / "f0", tmp_path / "f0.tmp"
    new.write_bytes(b"new")
    target = str(tmp_path if name == "listdir" else broken)
    order: list[str] = []
    writers: list[threading.Thread] = []
    real = getattr(module, name)

    def preempted(path: Any, *args: Any, **kwargs: Any) -> Any:
        if not writers and os.fsdecode(path) == target:
            writers.append(_replace_in_thread(new, broken, order))
            writers[0].join(0.3)
            order.append("read")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(module, name, preempted)
    fault_matrix._hold_rewrites(
        str(broken),
        True,
        tmp_path / "read",
        HOLD_S,
        lambda: True,
        lambda: True,
        fault_matrix._Opens(broken, True),
    )
    missing = finds_missing(broken)
    writers[0].join(HANG_S)
    assert (missing, order, broken.read_bytes()) == (
        True,
        ["read", "replaced"],
        b"new",
    )


@pytest.mark.usefixtures("restored")
def test_a_listing_reads_a_broken_entry_once_it_lists(tmp_path: Path) -> None:
    """A scandir of the directory that holds a broken entry reads it once it has
    listed entries, not when the call returns, since the entries are read as it
    iterates."""
    d, seen = tmp_path / "d", tmp_path / "read"
    d.mkdir()
    (d / "f1").write_bytes(b"x")
    fault_matrix._hold_rewrites(
        str(d / "f0"),
        True,
        seen,
        0.0,
        lambda: True,
        lambda: True,
        fault_matrix._Opens(d / "f0", True),
    )
    with os.scandir(d) as entries:
        before = seen.exists()
        names = [entry.name for entry in entries]
    assert (before, names, seen.exists()) == (False, ["f1"], True)


class _FakeTime:
    """The `time` of `tools/fault_matrix.py` on a clock that only its `sleep`
    advances, so a test reads how long a hold waited without the host's load."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.usefixtures("restored")
def test_stored_fault_hold_ends_after_its_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no read, the first replace waits `wait_s` and ends the hold, so the
    next replace does not wait."""
    clock = _FakeTime()
    monkeypatch.setattr(fault_matrix, "time", clock)
    broken = tmp_path / "f0"
    broken.write_bytes(b"broken")
    fault_matrix._hold_rewrites(
        str(broken),
        False,
        tmp_path / "read",
        0.3,
        lambda: True,
        lambda: True,
        fault_matrix._Opens(broken, False),
    )
    waits = []
    for body in (b"v1", b"v2"):
        (tmp_path / "tmp").write_bytes(body)
        start = clock.now
        os.replace(tmp_path / "tmp", broken)
        waits.append(round(clock.now - start, 3))
    assert (waits, broken.read_bytes()) == ([0.3, 0.0], b"v2")


@pytest.mark.usefixtures("restored")
def test_stored_fault_hold_ignores_calls_outside_a_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat outside a phase, such as the runner's cache preparation, is not the
    read the hold waits for, and a replace outside a phase does not wait."""
    clock = _FakeTime()
    monkeypatch.setattr(fault_matrix, "time", clock)
    broken, seen = tmp_path / "f0", tmp_path / "read"
    broken.write_bytes(b"broken")
    fault_matrix._hold_rewrites(
        str(broken),
        True,
        seen,
        5.0,
        lambda: False,
        lambda: False,
        fault_matrix._Opens(broken, True),
    )
    os.stat(broken)
    (tmp_path / "tmp").write_bytes(b"v1")
    os.replace(tmp_path / "tmp", broken)
    assert (seen.exists(), clock.now) == (False, 0.0)


@pytest.mark.parametrize(
    ("call", "read"),
    [
        pytest.param(lambda d: os.stat(d / "f0"), True, id="stat"),
        pytest.param(lambda d: os.open(d / "f0", os.O_RDONLY), True, id="open"),
        pytest.param(lambda d: os.stat(d / "f0" / "x"), True, id="under"),
        pytest.param(lambda d: os.listdir(d), True, id="holder-listing"),
        pytest.param(lambda d: os.stat(d / "f00"), False, id="longer-name"),
        pytest.param(lambda d: os.open(d / "f0", os.O_WRONLY), False, id="write"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_a_read_of_a_broken_entry_is_seen(
    tmp_path: Path, call: Callable[[Path], object], read: bool
) -> None:
    """For a fault that changed the entry, an open for reading, a stat, or a
    listing of the broken path or a path under it reads it in the scenario, and so
    does a listing of the directory that holds it. A rewrite or a longer name does
    not."""
    d, seen = tmp_path / "d", tmp_path / "read"
    d.mkdir()
    (d / "f0").write_bytes(b"x")
    (d / "f00").write_bytes(b"x")
    opens = fault_matrix._Opens(d / "f0", True)
    fault_matrix._hold_rewrites(
        str(d / "f0"), True, seen, 0.0, lambda: True, lambda: True, opens
    )
    with contextlib.suppress(OSError):
        got = call(d)
        if isinstance(got, int):
            os.close(got)
    assert seen.exists() == read


def _read_one(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    os.read(fd, 1)
    os.close(fd)


def _open_close(path: Path, flags: int) -> None:
    os.close(os.open(path, flags))


@pytest.mark.skipif(sys.platform != "linux", reason="inotify(7) is Linux only")
@pytest.mark.parametrize(
    ("calls", "read"),
    [
        pytest.param([_read_one], True, id="read"),
        pytest.param([os.stat], False, id="stat"),
        pytest.param([lambda p: _open_close(p, os.O_RDONLY)], False, id="open"),
        pytest.param(
            [lambda p: _open_close(p, os.O_WRONLY | os.O_TRUNC)], False, id="truncate"
        ),
        pytest.param(
            [lambda p: p.write_bytes(b"new"), _read_one], False, id="read-after-write"
        ),
        pytest.param(
            [_read_one, lambda p: p.write_bytes(b"new")], True, id="read-then-write"
        ),
    ],
)
def test_opens_counts_only_a_read_of_the_bytes(
    tmp_path: Path, calls: list[Callable[[Path], object]], read: bool
) -> None:
    """A fault in a file's bytes is read only by a read that returns them while
    the file still holds them, by any process. A stat, an open without a read, or
    a write does not read it, and a read after a write reads the new bytes."""
    path = tmp_path / "f0"
    path.write_bytes(b"broken")
    opens = fault_matrix._Opens(path, False)
    for call in calls:
        call(path)
    assert opens.drain() == read


@pytest.mark.skipif(sys.platform != "linux", reason="inotify(7) is Linux only")
def test_opens_sees_a_child_process_read(tmp_path: Path) -> None:
    """A read by a child process, which the scenario's own calls do not show,
    counts once, and the drain after it sees nothing new."""
    path = tmp_path / "f0"
    path.write_bytes(b"x")
    opens = fault_matrix._Opens(path, False)
    before = opens.drain()
    subprocess.run(["cat", str(path)], check=True, capture_output=True)
    assert (before, opens.drain(), opens.drain()) == (False, True, False)


@pytest.mark.skipif(sys.platform != "linux", reason="inotify(7) is Linux only")
@pytest.mark.parametrize(
    ("mask", "read"),
    [
        pytest.param(None, True, id="nothing-lost"),
        pytest.param(0x4000, False, id="queue-overflow"),
        pytest.param(0x8000, False, id="watch-removed"),
        pytest.param(0x2000, False, id="unmounted"),
    ],
)
def test_a_read_after_lost_events_is_no_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mask: int | None, read: bool
) -> None:
    """A read that follows an event after which the file's events are unknown,
    an overflow of the queue, a removed watch, or an unmounted file system,
    may follow a lost write that ended the fault, so it is no read of the
    fault, and the fault counts as ended."""
    path = tmp_path / "f0"
    path.write_bytes(b"broken")
    opens = fault_matrix._Opens(path, False)
    planted = [] if mask is None else [struct.pack("iIII", -1, mask, 0, 0)]
    real_read = os.read

    def read_queue(fd: int, size: int) -> bytes:
        return planted.pop() if planted else real_read(fd, size)

    _read_one(path)
    monkeypatch.setattr(os, "read", read_queue)
    assert (opens.drain(), opens.ended) == (read, not read)


@pytest.mark.usefixtures("restored")
def test_a_read_after_the_hold_ends_is_no_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that recreates a deleted file waits out the hold, which no read
    ended, so a stat of the new file afterwards reads no fault."""
    monkeypatch.setattr(fault_matrix, "time", _FakeTime())
    broken, seen = tmp_path / "f0", tmp_path / "read"
    opens = fault_matrix._Opens(broken, True)
    fault_matrix._hold_rewrites(
        str(broken), True, seen, 0.3, lambda: True, lambda: True, opens
    )
    (tmp_path / "tmp").write_bytes(b"v1")
    os.replace(tmp_path / "tmp", broken)
    os.stat(broken)
    assert (seen.exists(), (tmp_path / "read.released").exists()) == (False, True)


class _Phase:
    """A phase of the scenario of `_planted`, named `name`, that runs `body`."""

    def __init__(self, name: str, body: Callable[[], object]) -> None:
        self.name = name
        self.body = body

    def __call__(self) -> None:
        self.body()


@pytest.mark.parametrize(
    ("place", "planted"),
    [
        pytest.param(None, ["phase a", "phase a"], id="first-phase"),
        pytest.param(
            fault_matrix.Place(("*",), "b"), ["", "phase b"], id="named-phase"
        ),
        pytest.param(fault_matrix.Place(("*.idx",)), ["", ""], id="no-match"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_stored_fault_lands_at_a_phase_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    place: fault_matrix.Place | None,
    planted: list[str],
) -> None:
    """A stored fault lands after setup and the runner's cache preparation, at the
    start of the first phase that finds a file its `Place` names, though the file
    was there at the end of setup, and the run's `read` file says when the
    benchmark read it."""
    if place is not None:
        monkeypatch.setitem(fault_matrix.PLACES, "test.scenario", place)
    f0, stage = tmp_path / "target" / "f0", tmp_path / "planted"
    f0.parent.mkdir()
    f0.write_bytes(b"xx")
    scenario, ctx, _ = _planted(tmp_path, "lost_write", rank=0)
    seen: list[str] = []
    for name in ("a", "b"):
        scenario.run_phase(_Phase(name, lambda: None), ctx, 0, 0)
        seen.append(stage.read_text().strip() if stage.exists() else "")
    read = (tmp_path / "read").exists()
    assert (seen, read, f0.read_bytes() == bytes(2)) == (
        planted,
        False,
        planted[-1] != "",
    )
    scenario.verify(ctx, lambda: f0.read_bytes())
    assert (tmp_path / "read").exists() == (planted[-1] != "")


@pytest.mark.parametrize(
    ("named", "others", "hit"),
    [
        pytest.param(["b/y"], [], "b/y", id="named-file"),
        pytest.param(["b/y"], [["a/x"]], "b/y", id="rank-0-first"),
        pytest.param(["b/gone", "a/x"], [], "a/x", id="missing-skipped"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_stored_fault_lands_on_the_declared_read_set(
    tmp_path: Path, named: list[str], others: list[list[str]], hit: str
) -> None:
    """A stored fault breaks the first existing file that the ranks named for the
    phase, rank 0's names first, not the first file by path."""
    scenario, ctx, log = _planted(tmp_path, "corrupt_byte", rank=0)
    for name in ("a/x", "b/y"):
        (ctx.target / name).parent.mkdir(exist_ok=True)
        (ctx.target / name).write_bytes(b"0123")
    ctx.read_sets = {"race": [str(ctx.target / n) for n in named]}
    ctx.others = [{"race": [str(ctx.target / n) for n in o]} for o in others]
    scenario.run_phase(_Phase("race", lambda: None), ctx, 0, 0)
    assert log.read_text() == f"{ctx.target / hit}\n"


@pytest.mark.usefixtures("restored")
def test_stage_no_rank_named_lands_nothing(tmp_path: Path) -> None:
    """Once any rank names read sets, a phase that none names breaks nothing, and
    the fault lands at the stage that names a file."""
    scenario, ctx, log = _planted(tmp_path, "corrupt_byte", rank=0)
    (ctx.target / "a").write_bytes(b"0123")
    (ctx.target / "b").write_bytes(b"0123")
    ctx.read_sets = {"verify": [str(ctx.target / "b")]}
    scenario.run_phase(_Phase("race", lambda: None), ctx, 0, 0)
    assert log.read_text() == ""
    scenario.verify(ctx, None)
    assert (log.read_text(), (tmp_path / "planted").read_text()) == (
        f"{ctx.target / 'b'}\n",
        "verify\n",
    )


@pytest.mark.parametrize(
    ("fault", "named", "hit"),
    [
        pytest.param("corrupt_byte", ["d"], "d/1", id="directory-in-path-order"),
        pytest.param("deleted", ["d/2", "d"], "d/2", id="named-order-first"),
        pytest.param("deleted", ["d/2", "d/1", "d/2"], "d/2", id="first-naming"),
        pytest.param("dir_to_file", ["d"], "d", id="named-directory"),
        pytest.param("dir_to_file", ["d/2"], "d", id="directory-of-a-named-file"),
    ],
)
def test_declared_paths_name_files_under_them(
    tmp_path: Path, fault: str, named: list[str], hit: str
) -> None:
    """A named directory names every file under it, in path order after the paths
    named before it, and a leaf directory is named also when it holds a named
    file, since a read of the file looks its name up there. The unnamed `c` comes
    first by path."""
    for name in ("c/0", "d/2", "d/1"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"0123")
    planted = fault_matrix.FAULTS[fault]
    assert isinstance(planted, fault_matrix.StoredFault)
    paths = tuple(str(tmp_path / n) for n in named)
    place = fault_matrix.Place(paths=paths)
    assert planted.plant(tmp_path, tmp_path / "w", place) == tmp_path / hit


class _Ctx:
    """The part of `RunContext` that `_plant` reads, on rank 0 of a world of two
    whose other rank named the read sets `others`."""

    def __init__(self, target: Path) -> None:
        self.target = target
        self.workdir = target / "prism-run"
        self.comm = self
        self.rank = self
        self.world_size = 2
        self.deferred_calls: list[Callable[[], None]] = []
        self.verified_calls: list[Callable[[], None]] = []
        self.read_sets: dict[str, list[str]] = {}
        self.others: list[dict[str, list[str]]] = []

    def barrier(self) -> None:
        pass

    def gather(self, mine: dict[str, list[str]]) -> list[dict[str, list[str]]]:
        return [mine, *self.others]


def _planted(tmp_path: Path, fault: str, rank: int) -> tuple[Any, _Ctx, Path]:
    """A scenario class whose phase and verify run the function they are given as
    the phase and as the params, planted with `fault` on rank `rank`, its context,
    and its log. Each phase is a `_Phase`."""

    class Scenario:
        name = "test.scenario"

        def setup(self, ctx: Any, params: Any) -> None:
            pass

        def run_phase(self, op: Any, ctx: Any, params: Any, rec: Any) -> None:
            op()

        def verify(self, ctx: Any, params: Any) -> Any:
            return None if params is None else params()

    target = tmp_path / "target"
    target.mkdir(exist_ok=True)
    ctx = _Ctx(target)
    log = tmp_path / "broken"
    log.touch()
    fault_matrix._plant(fault, Scenario, log, rank)
    Scenario().setup(ctx, None)
    return Scenario(), ctx, log


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("rank", [0, 1])
def test_a_planted_verify_returns_the_scenarios_doc(tmp_path: Path, rank: int) -> None:
    """The planted `verify` returns the doc that the scenario's `verify` returned,
    which the runner carries to the scenario's `judge`, on the rank that plants a
    stored fault and on the other."""
    scenario, ctx, _ = _planted(tmp_path, "corrupt_byte", rank)
    assert scenario.verify(ctx, lambda: {"unread": [], "rank": rank}) == {
        "unread": [],
        "rank": rank,
    }


@pytest.mark.usefixtures("restored")
def test_a_read_as_soon_as_the_phase_barrier_ends_lets_the_rewrite_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read of the broken file that another rank makes as soon as it leaves the
    last barrier before a phase counts on a rank that leaves it later, so that
    rank's rewrite goes once the read is seen, as a board writer's publish after
    a reader's first read must, and is not held until `HOLD_S` passes with the
    read drained unseen."""
    monkeypatch.setattr(fault_matrix, "HOLD_S", 2.0)
    scenario, ctx, log = _planted(tmp_path, "corrupt_byte", rank=0)
    f0, _ = _two_files(ctx)
    ctx.read_sets["p"] = [str(f0)]
    barrier = ctx.barrier

    def read_then_meet() -> None:
        # The other rank's read, after the watch exists, before this rank goes on.
        for broken in log.read_text().splitlines():
            Path(broken).read_bytes()
        barrier()

    monkeypatch.setattr(ctx, "barrier", read_then_meet)
    tmp = ctx.target / "f0.tmp"
    tmp.write_bytes(b"wxyz")
    scenario.run_phase(_Phase("p", lambda: os.replace(tmp, f0)), ctx, 0, 0)
    assert (tmp_path / "read").exists()


@pytest.mark.usefixtures("restored")
def test_call_fault_holds_other_ranks_until_it_fires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a rank other than 0, a rename under the target in a phase waits until rank
    0's fault has fired, so that rank cannot take every rename first. The hold
    waits up to `HOLD_S` and the test up to `HANG_S` for the rename."""
    monkeypatch.setattr(fault_matrix, "HOLD_S", HOLD_S)
    scenario, ctx, log = _planted(tmp_path, "rename_twice", rank=1)
    (ctx.target / "t0").touch()
    order: list[str] = []

    def rename() -> None:
        os.rename(ctx.target / "t0", ctx.target / "t1")
        order.append("renamed")

    thread = threading.Thread(
        target=scenario.run_phase, args=(_Phase("p", rename), ctx, 0, 0)
    )
    thread.start()
    thread.join(0.3)
    order.append("fired")
    log.write_text(f"{ctx.target / 'x'}\n")
    thread.join(HANG_S)
    assert (order, (ctx.target / "t1").exists()) == (["fired", "renamed"], True)


@pytest.mark.usefixtures("restored")
def test_call_fault_breaks_rank_0s_first_call(tmp_path: Path) -> None:
    """`rename_twice` on rank 0 renames, raises ENOENT, and logs the path, once."""
    scenario, ctx, log = _planted(tmp_path, "rename_twice", rank=0)
    for name in ("a", "b"):
        (ctx.target / name).touch()
    with pytest.raises(FileNotFoundError):
        scenario.run_phase(
            _Phase("p", lambda: os.rename(ctx.target / "a", ctx.target / "a2")),
            ctx,
            0,
            0,
        )
    scenario.run_phase(
        _Phase("p", lambda: os.rename(ctx.target / "b", ctx.target / "b2")),
        ctx,
        0,
        0,
    )
    assert (log.read_text(), sorted(p.name for p in ctx.target.iterdir())) == (
        f"{ctx.target / 'a'}\n",
        ["a2", "b2"],
    )


@pytest.mark.usefixtures("restored")
def test_rename_lost_logs_the_destination(tmp_path: Path) -> None:
    """`rename_lost` leaves both names as they were and logs the destination, the
    name a check reads, which still holds the previous file."""
    scenario, ctx, log = _planted(tmp_path, "rename_lost", rank=0)
    (ctx.target / "f.tmp").write_bytes(b"new")
    (ctx.target / "f").write_bytes(b"old")
    rename = _Phase("p", lambda: os.replace(ctx.target / "f.tmp", ctx.target / "f"))
    scenario.run_phase(rename, ctx, 0, 0)
    assert (
        log.read_text(),
        (ctx.target / "f").read_bytes(),
        (ctx.target / "f.tmp").read_bytes(),
    ) == (f"{ctx.target / 'f'}\n", b"old", b"new")


@pytest.mark.usefixtures("restored")
def test_call_nth_breaks_the_nth_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `call_nth` of 2 for `rename_lost`, the first rename renames, the second
    is lost and logs its destination, and the third renames again."""
    place = fault_matrix.Place(call_nth={"rename_lost": 2})
    monkeypatch.setitem(fault_matrix.PLACES, "test.scenario", place)
    scenario, ctx, log = _planted(tmp_path, "rename_lost", rank=0)
    for name in ("a", "b", "c"):
        (ctx.target / name).touch()
        rename = functools.partial(
            os.rename, ctx.target / name, ctx.target / f"{name}2"
        )
        scenario.run_phase(_Phase("p", rename), ctx, 0, 0)
    assert (log.read_text(), sorted(p.name for p in ctx.target.iterdir())) == (
        f"{ctx.target / 'b2'}\n",
        ["a2", "b", "c2"],
    )


def test_replace_rename_lost_lands_on_the_last_round() -> None:
    """The lost rename of `coord.replace` is its smoke row's writer's last, whose
    loss no later round hides."""
    replaces = json.loads(smoke.PARAMS.read_text())["coord.replace"]["replaces"]
    assert fault_matrix.PLACES["coord.replace"].call_nth == {"rename_lost": replaces}


@pytest.mark.usefixtures("restored")
def test_call_fault_skips_the_runners_calls(tmp_path: Path) -> None:
    """A stat between setup and the phase, as the runner's cache preparation makes,
    does not meet `estale`, so the fault is left for the phase's first stat."""
    scenario, ctx, log = _planted(tmp_path, "estale", rank=0)
    (ctx.target / "f0").write_bytes(b"x")
    size = os.stat(ctx.target / "f0").st_size
    with pytest.raises(OSError) as raised:
        scenario.run_phase(_Phase("p", lambda: os.stat(ctx.target / "f0")), ctx, 0, 0)
    assert (size, raised.value.errno, log.read_text()) == (
        1,
        errno.ESTALE,
        f"{ctx.target / 'f0'}\n",
    )


@pytest.mark.parametrize("where", ["deferred", "verify", "after_verify"])
@pytest.mark.usefixtures("restored")
def test_call_fault_meets_every_call_of_the_scenario(
    tmp_path: Path, where: str
) -> None:
    """`estale` meets a stat in a call the phase deferred, in verify, and in a call
    queued to run after verify, all of which the scenario makes."""
    scenario, ctx, log = _planted(tmp_path, "estale", rank=0)
    (ctx.target / "f0").write_bytes(b"x")

    def stat() -> None:
        os.stat(ctx.target / "f0")

    def queue() -> None:
        (ctx.deferred_calls if where == "deferred" else ctx.verified_calls).append(stat)

    phase = _Phase("p", queue if where != "verify" else lambda: None)
    scenario.run_phase(phase, ctx, 0, 0)
    with pytest.raises(OSError) as raised:
        if where == "verify":
            scenario.verify(ctx, stat)
        elif where == "deferred":
            ctx.deferred_calls.pop()()
        else:
            scenario.verify(ctx, None)
            ctx.verified_calls.pop()()
    assert (raised.value.errno, log.read_text()) == (
        errno.ESTALE,
        f"{ctx.target / 'f0'}\n",
    )


def _stat(path: Path, write: Callable[..., int]) -> None:
    os.stat(path)


def _read_after_write(path: Path, write: Callable[..., int]) -> None:
    """Change `path` through `write`, an `os.open` the fault does not see, as
    another rank's write, then read it."""
    fd = write(path, os.O_WRONLY | os.O_APPEND)
    os.write(fd, b"+")
    os.close(fd)
    _read(path)


@pytest.mark.parametrize(
    ("fault", "call"),
    [
        ("estale", _stat),
        ("enoent_once", _stat),
        ("slow_call", _stat),
        ("eio", _read_after_write),
        ("short_read", _read_after_write),
        ("stale_read", _read_after_write),
    ],
)
@pytest.mark.parametrize(
    ("rank", "fired"),
    [
        pytest.param(1, ["b"], id="its-rank-and-phase"),
        pytest.param(0, [], id="other-rank"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_read_faults_land_where_their_place_says(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    call: Callable[[Path, Callable[..., int]], None],
    rank: int,
    fired: list[str],
) -> None:
    """With a `Place` of rank 1 and phase b, a fault on reads breaks only a call of
    rank 1 in phase b, as a reader's, and never a call of rank 0 or of phase a.
    Rank 0 holds its calls in phase b for the fault, here for 0.1 s."""
    place = fault_matrix.Place(call_rank=1, call_phase="b")
    monkeypatch.setitem(fault_matrix.PLACES, "test.scenario", place)
    monkeypatch.setattr(fault_matrix, "HOLD_S", 0.1)
    monkeypatch.setattr(fault_matrix, "SLOW_S", 0.0)
    write = os.open
    scenario, ctx, log = _planted(tmp_path, fault, rank=rank)
    path = ctx.target / "f0"
    path.write_bytes(b"x")
    ctx.read_sets.update(a=[str(path)], b=[str(path)])
    met: list[str] = []
    for name in ("a", "b"):
        try:
            scenario.run_phase(_Phase(name, lambda: call(path, write)), ctx, 0, 0)
        except OSError:
            pass
        if log.read_text() and not met:
            met.append(name)
    assert (met, log.read_text()) == (fired, f"{path}\n" if fired else "")


@pytest.mark.parametrize(
    ("calls", "met"),
    [
        pytest.param(None, [("stat", errno.ESTALE)], id="any-call"),
        pytest.param(("open",), [("open", errno.ESTALE)], id="open-only"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_estale_breaks_only_the_calls_its_place_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: tuple[str, ...] | None,
    met: list[tuple[str, int]],
) -> None:
    """With `Place.calls` of `open`, `estale` lets the stat that primes a poll
    through and breaks the poll's open, and without it breaks the first call."""
    place = fault_matrix.Place(call_rank=0, call_phase="p", calls=calls)
    monkeypatch.setitem(fault_matrix.PLACES, "test.scenario", place)
    scenario, ctx, log = _planted(tmp_path, "estale", rank=0)
    (ctx.target / "f0").write_bytes(b"x")
    got: list[tuple[str, int]] = []

    def prime_then_poll() -> None:
        for name, call in (
            ("stat", lambda: os.stat(ctx.target / "f0")),
            ("open", lambda: os.close(os.open(ctx.target / "f0", os.O_RDONLY))),
        ):
            try:
                call()
            except OSError as err:
                got.append((name, err.errno or 0))

    scenario.run_phase(_Phase("p", prime_then_poll), ctx, 0, 0)
    assert (got, log.read_text()) == (met, f"{ctx.target / 'f0'}\n")


@pytest.mark.parametrize(
    ("call", "broken"),
    [
        pytest.param(lambda d: os.listdir(d), "d", id="listdir"),
        pytest.param(lambda d: list(os.scandir(d)), "d", id="scandir"),
        pytest.param(lambda d: Path(d, "f0").read_bytes(), "d/f0", id="read_bytes"),
        pytest.param(lambda d: Path(d, "f0").read_text(), "d/f0", id="read_text"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_estale_breaks_listings_and_path_reads(
    tmp_path: Path, call: Any, broken: str
) -> None:
    """`estale` breaks a directory listing and a read through `Path`, as an NFS
    client's stale handle does, and not only `open` and `stat`."""
    scenario, ctx, log = _planted(tmp_path, "estale", rank=0)
    (ctx.target / "d").mkdir()
    (ctx.target / "d" / "f0").write_bytes(b"x")
    with pytest.raises(OSError) as raised:
        scenario.run_phase(_Phase("p", lambda: call(ctx.target / "d")), ctx, 0, 0)
    assert (raised.value.errno, log.read_text()) == (
        errno.ESTALE,
        f"{ctx.target / broken}\n",
    )


def _read(path: Path) -> tuple[bytes, int]:
    """The bytes of `path` read through one `os.open` and `os.read`, and the size
    `os.fstat` gives the fd."""
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.read(fd, 100), os.fstat(fd).st_size
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    ("named", "write", "reads", "broken"),
    [
        pytest.param(
            "p",
            "other",
            [(b"v1", 2), (b"v1", 2), (b"v2!", 3)],
            "f",
            id="another-rank-writes",
        ),
        pytest.param(
            "verify",
            "other",
            [(b"v1", 2), (b"v1", 2), (b"v2!", 3)],
            "f",
            id="verify",
        ),
        pytest.param(
            "q",
            "other",
            [(b"v1", 2), (b"v2!", 3), (b"v2!", 3)],
            None,
            id="named-for-another-stage",
        ),
        pytest.param(
            "p", "own", [(b"v1", 2), (b"v2!", 3), (b"v2!", 3)], None, id="own-write"
        ),
        pytest.param(
            "p", "none", [(b"v1", 2), (b"v1", 2), (b"v1", 2)], None, id="unchanged"
        ),
    ],
)
@pytest.mark.usefixtures("restored")
def test_stale_read_returns_the_bytes_of_the_stage_start(
    tmp_path: Path,
    named: str,
    write: str,
    reads: list[tuple[bytes, int]],
    broken: str | None,
) -> None:
    """At the start of a phase or of verify the fault keeps the bytes of the files
    the rank names as read in it. Its first open of one that another rank changed
    since returns them, once, and an open of a file named for another stage, after
    this rank's own write, or of an unchanged file, reads the file as it is."""
    other_open = os.open
    scenario, ctx, log = _planted(tmp_path, "stale_read", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"v1")
    ctx.read_sets[named] = [str(ctx.target)]
    got: list[tuple[bytes, int]] = []

    def phase() -> None:
        got.append(_read(path))
        if write != "none":
            opener = other_open if write == "other" else os.open
            fd = opener(path, os.O_WRONLY | os.O_TRUNC)
            os.write(fd, b"v2!")
            os.close(fd)
        got.append(_read(path))
        got.append(_read(path))

    if named == "verify":
        scenario.verify(ctx, phase)
    else:
        scenario.run_phase(_Phase("p", phase), ctx, 0, 0)
    logged = "" if broken is None else f"{ctx.target / broken}\n"
    assert (got, log.read_text()) == (reads, logged)


def _read_fd(fd: int, call: str) -> bytes:
    """Read up to 100 bytes by `call` and check that `readv` leaves the tail zeroed."""
    if call == "read":
        return os.read(fd, 100)
    if call == "pread":
        return os.pread(fd, 100, 0)
    buf = bytearray(100)
    n = os.readv(fd, [buf])
    assert bytes(buf[n:]) == bytes(100 - n)
    return bytes(buf[:n])


@pytest.mark.parametrize("call", ["read", "pread", "readv"])
@pytest.mark.usefixtures("restored")
def test_stale_read_catches_a_write_between_open_and_read(
    tmp_path: Path, call: str
) -> None:
    """An open that finds the stage start's bytes lets its fd through. When
    another rank rewrites the file in place before the fd's first read, that read
    returns the stage start's bytes, the fd then reads the stage start's file,
    and the next open reads the file as it is. `read` and `readv` advance the fd
    by the bytes they return, and `pread` preserves its position."""
    other_open = os.open
    scenario, ctx, log = _planted(tmp_path, "stale_read", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"v1")
    ctx.read_sets["p"] = [str(ctx.target)]
    got: list[tuple[bytes, int, int] | tuple[bytes, int]] = []

    def phase() -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            writer = other_open(path, os.O_WRONLY | os.O_TRUNC)
            try:
                os.write(writer, b"v2!")
            finally:
                os.close(writer)
            data = _read_fd(fd, call)
            position = os.lseek(fd, 0, os.SEEK_CUR)
            got.append((data, os.fstat(fd).st_size, position))
        finally:
            os.close(fd)
        got.append(_read(path))

    scenario.run_phase(_Phase("p", phase), ctx, 0, 0)
    assert (*got, log.read_text()) == (
        (b"v1", 2, 0 if call == "pread" else 2),
        (b"v2!", 3),
        f"{path}\n",
    )


@pytest.mark.usefixtures("restored")
def test_stale_read_leaves_a_pipe_that_reuses_the_fd_alone(tmp_path: Path) -> None:
    """A read through an fd number that a pipe took after the open's fd was
    closed returns the pipe's bytes, and the next open of the changed file
    returns the stage start's bytes."""
    other_open = os.open
    scenario, ctx, log = _planted(tmp_path, "stale_read", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"v1")
    ctx.read_sets["p"] = [str(ctx.target)]
    got: list[bytes | tuple[bytes, int]] = []

    def phase() -> None:
        fd = os.open(path, os.O_RDONLY)
        os.close(fd)
        writer = other_open(path, os.O_WRONLY | os.O_TRUNC)
        try:
            os.write(writer, b"v2!")
        finally:
            os.close(writer)
        read_end, write_end = os.pipe()
        try:
            assert read_end == fd
            os.write(write_end, b"pipe")
            got.append(os.read(read_end, 100))
        finally:
            os.close(read_end)
            os.close(write_end)
        got.append(_read(path))

    scenario.run_phase(_Phase("p", phase), ctx, 0, 0)
    assert (*got, log.read_text()) == (b"pipe", (b"v1", 2), f"{path}\n")


@pytest.mark.parametrize("call", ["read", "pread", "readv"])
@pytest.mark.usefixtures("restored")
def test_stale_read_judges_no_fd_that_an_earlier_stage_opened(
    tmp_path: Path, call: str
) -> None:
    """The reads of an fd that an open of an earlier phase let through are not
    judged in a later phase, so they show another rank's change."""
    other_open = os.open
    scenario, ctx, log = _planted(tmp_path, "stale_read", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"v1")
    ctx.read_sets["p"] = [str(ctx.target)]
    ctx.read_sets["q"] = [str(ctx.target)]
    fd: int | None = None
    reads: list[bytes] = []

    def open_for_reading() -> None:
        nonlocal fd
        fd = os.open(path, os.O_RDONLY)

    def write_and_read() -> None:
        assert fd is not None
        writer = other_open(path, os.O_WRONLY | os.O_TRUNC)
        try:
            os.write(writer, b"v2!")
        finally:
            os.close(writer)
        reads.append(_read_fd(fd, call))

    try:
        scenario.run_phase(_Phase("p", open_for_reading), ctx, 0, 0)
        scenario.run_phase(_Phase("q", write_and_read), ctx, 0, 0)
    finally:
        if fd is not None:
            os.close(fd)
    assert (reads, log.read_text()) == ([b"v2!"], "")


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.usefixtures("restored")
def test_enoent_once_raises_once_on_an_existing_file(
    tmp_path: Path, exists: bool
) -> None:
    """`enoent_once` raises ENOENT naming the path on the first stat of an existing
    file, and never on a missing one, whose stat raises ENOENT anyway."""
    scenario, ctx, log = _planted(tmp_path, "enoent_once", rank=0)
    path = ctx.target / "f"
    if exists:
        path.write_bytes(b"x")
    met: list[tuple[int, str]] = []

    def stat_twice() -> None:
        for _ in range(2):
            try:
                os.stat(path)
                met.append((0, ""))
            except OSError as err:
                met.append((err.errno or 0, err.filename))

    scenario.run_phase(_Phase("p", stat_twice), ctx, 0, 0)
    missing = (errno.ENOENT, str(path))
    assert (met, log.read_text()) == (
        ([missing, (0, "")], f"{path}\n") if exists else ([missing, missing], "")
    )


def _read_file(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _read_lines(path: Path) -> bytes:
    with open(path, "rb") as f:
        return b"".join(f)


def _read_fdopen(path: Path) -> bytes:
    with os.fdopen(os.open(path, os.O_RDONLY), "rb") as f:
        return f.read()


@pytest.mark.usefixtures("restored")
def test_enoent_once_leaves_listings_alone(tmp_path: Path) -> None:
    """`enoent_once` lists a directory as it is, and breaks the stat after it."""
    scenario, ctx, log = _planted(tmp_path, "enoent_once", rank=0)
    (ctx.target / "d").mkdir()
    (ctx.target / "d" / "f").write_bytes(b"x")
    listed: list[object] = []

    def list_then_stat() -> None:
        listed.append(os.listdir(ctx.target / "d"))
        with pytest.raises(FileNotFoundError):
            os.stat(ctx.target / "d" / "f")

    scenario.run_phase(_Phase("p", list_then_stat), ctx, 0, 0)
    assert (listed, log.read_text()) == ([["f"]], f"{ctx.target / 'd' / 'f'}\n")


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda p: _read(p)[0], id="os.read"),
        pytest.param(_read_file, id="file-object"),
        pytest.param(_read_lines, id="file-lines"),
        pytest.param(Path.read_bytes, id="path"),
        pytest.param(_read_fdopen, id="fdopen"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_eio_breaks_the_first_read(tmp_path: Path, read: Any) -> None:
    """`eio` raises EIO naming the path on the first read of a file, through `os`
    or a file object, and the next read returns the bytes."""
    scenario, ctx, log = _planted(tmp_path, "eio", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"0123456789")
    met: list[object] = []

    def twice() -> None:
        for _ in range(2):
            try:
                met.append(read(path))
            except OSError as err:
                met.append((err.errno, err.filename))

    scenario.run_phase(_Phase("p", twice), ctx, 0, 0)
    assert (met, log.read_text()) == (
        [(errno.EIO, str(path)), b"0123456789"],
        f"{path}\n",
    )


def _replace(path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(b"new")
    os.rename(tmp, path)


@pytest.mark.parametrize(
    "remove",
    [pytest.param(_replace, id="replaced"), pytest.param(os.unlink, id="unlinked")],
)
@pytest.mark.usefixtures("restored")
def test_eio_names_a_file_gone_after_its_open_by_the_path_it_had(
    tmp_path: Path, remove: Callable[[Path], object]
) -> None:
    """`eio` names a read of a file that a rename replaced, or an unlink removed,
    after its open by the path the file had, the path its reader opened, and not
    by the path with " (deleted)" that /proc gives once that path is gone."""
    scenario, ctx, log = _planted(tmp_path, "eio", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"0123456789")
    met: list[object] = []

    def read_after_removal() -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            remove(path)
            os.readv(fd, [bytearray(10)])
        except OSError as err:
            met.append((err.errno, err.filename))
        finally:
            os.close(fd)

    scenario.run_phase(_Phase("p", read_after_removal), ctx, 0, 0)
    assert (met, log.read_text()) == ([(errno.EIO, str(path))], f"{path}\n")


@pytest.mark.parametrize(
    ("read", "got"),
    [
        pytest.param(
            lambda fd: [os.read(fd, 100), os.read(fd, 100)],
            [b"01234", b"56789"],
            id="read",
        ),
        pytest.param(
            lambda fd: [os.pread(fd, 8, 0), os.pread(fd, 8, 0)],
            [b"0123", b"01234567"],
            id="pread",
        ),
        pytest.param(
            lambda fd: [(b := bytearray(10), os.readv(fd, [b]))[1] for _ in "ab"],
            [5, 5],
            id="readv",
        ),
    ],
)
@pytest.mark.usefixtures("restored")
def test_short_read_returns_half_of_one_read(
    tmp_path: Path, read: Any, got: list[object]
) -> None:
    """`short_read` makes the first read return half of the bytes it would have
    returned, and the next read returns the rest as asked."""
    scenario, ctx, log = _planted(tmp_path, "short_read", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"0123456789")
    fd = os.open(path, os.O_RDONLY)
    reads: list[object] = []
    try:
        scenario.run_phase(_Phase("p", lambda: reads.extend(read(fd))), ctx, 0, 0)
    finally:
        os.close(fd)
    assert (reads, log.read_text()) == (got, f"{path}\n")


@pytest.mark.usefixtures("restored")
def test_short_read_reads_a_pipe_in_full(tmp_path: Path) -> None:
    """`short_read` shortens only reads of a regular file, so a read of a pipe, as
    from a child process, returns every byte it asks for."""
    scenario, ctx, log = _planted(tmp_path, "short_read", rank=0)
    r, w = os.pipe()
    os.write(w, b"0123456789")
    os.close(w)
    reads: list[bytes] = []
    try:
        scenario.run_phase(
            _Phase("p", lambda: reads.append(os.read(r, 100))), ctx, 0, 0
        )
    finally:
        os.close(r)
    assert (reads, log.read_text()) == ([b"0123456789"], "")


@pytest.mark.usefixtures("restored")
def test_eio_leaves_a_file_opened_for_writing_as_it_is(tmp_path: Path) -> None:
    """`eio` gives a file object opened for writing back as `open` made it, so a
    writer that needs a real file object gets one, and breaks no call."""
    scenario, ctx, log = _planted(tmp_path, "eio", rank=0)
    path = ctx.target / "f"
    kinds: list[str] = []

    def write() -> None:
        with open(path, "wb") as f:
            kinds.append(type(f).__name__)
            f.write(b"x")

    scenario.run_phase(_Phase("p", write), ctx, 0, 0)
    assert (kinds, path.read_bytes(), log.read_text()) == (["BufferedWriter"], b"x", "")


@pytest.mark.usefixtures("restored")
def test_slow_call_waits_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`slow_call` waits `SLOW_S` before the first stat, and not before the next."""
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    scenario, ctx, log = _planted(tmp_path, "slow_call", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"x")
    scenario.run_phase(_Phase("p", lambda: (os.stat(path), os.stat(path))), ctx, 0, 0)
    assert (slept, log.read_text()) == ([2.0], f"{path}\n")


def _unlinkat(target: Path) -> None:
    fd = os.open(target / "d", os.O_RDONLY)
    try:
        os.unlink("f", dir_fd=fd)
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    ("remove", "broken", "left"),
    [
        pytest.param(lambda t: os.unlink(t / "d" / "f"), "d/f", "d/f", id="unlink"),
        pytest.param(lambda t: os.remove(t / "d" / "f"), "d/f", "d/f", id="remove"),
        pytest.param(
            lambda t: (t / "d" / "f").unlink(),
            "d/f",
            "d/f",
            id="path",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 11),
                reason="Path.unlink of Python 3.10 calls the os.unlink it bound at "
                "import, which no patch reaches",
            ),
        ),
        pytest.param(_unlinkat, "d/f", "d/f", id="unlinkat"),
        pytest.param(lambda t: os.rmdir(t / "e"), "e", "e", id="rmdir"),
        pytest.param(lambda t: shutil.rmtree(t / "d"), "d/f", "d/f", id="rmtree"),
        pytest.param(
            lambda t: os.replace(t / "g", t / "d" / "f"), "d/f", "g", id="replace-over"
        ),
        pytest.param(
            lambda t: os.rename(t / "g", t / "d" / "f"), "d/f", "g", id="rename-over"
        ),
    ],
)
@pytest.mark.usefixtures("restored")
def test_failed_removal_breaks_rank_0s_first_removal(
    tmp_path: Path, remove: Callable[[Path], None], broken: str, left: str
) -> None:
    """`failed_removal` makes rank 0's first removal under the target in a phase,
    an unlink by path or relative to a directory fd, an rmdir, or a rename onto a
    name that exists, raise EIO, leaves the entry, and logs the entry it would
    remove, once."""
    scenario, ctx, log = _planted(tmp_path, "failed_removal", rank=0)
    for d in ("d", "e"):
        (ctx.target / d).mkdir()
    (ctx.target / "d" / "f").write_bytes(b"x")
    (ctx.target / "g").write_bytes(b"y")
    with pytest.raises(OSError) as raised:
        scenario.run_phase(_Phase("p", lambda: remove(ctx.target)), ctx, 0, 0)
    assert (raised.value.errno, (ctx.target / left).exists(), log.read_text()) == (
        errno.EIO,
        True,
        f"{ctx.target / broken}\n",
    )
    scenario.run_phase(_Phase("p", lambda: remove(ctx.target)), ctx, 0, 0)
    assert not (ctx.target / left).exists()


@pytest.mark.usefixtures("restored")
def test_failed_removal_lets_a_rename_to_a_new_name_through(tmp_path: Path) -> None:
    """A rename onto a name that does not exist removes nothing, so
    `failed_removal` lets it through and waits for a removal."""
    scenario, ctx, log = _planted(tmp_path, "failed_removal", rank=0)
    (ctx.target / "t0").write_bytes(b"x")
    scenario.run_phase(
        _Phase("p", lambda: os.rename(ctx.target / "t0", ctx.target / "t1")), ctx, 0, 0
    )
    assert (sorted(p.name for p in ctx.target.iterdir()), log.read_text()) == (
        ["t1"],
        "",
    )


def _replace_dir(path: Path) -> None:
    new = path.with_name(f"{path.name}.new")
    new.mkdir()
    os.rename(new, path)


@pytest.mark.parametrize(
    "remove",
    [pytest.param(os.rmdir, id="removed"), pytest.param(_replace_dir, id="replaced")],
)
@pytest.mark.usefixtures("restored")
def test_failed_removal_names_an_unlinkat_in_a_directory_gone_after_its_open(
    tmp_path: Path, remove: Callable[[Path], object]
) -> None:
    """`failed_removal` names an unlink relative to a directory fd, whose directory
    an rmdir removed or a rename replaced after its open, by the path the
    directory had, joined to the name."""
    scenario, ctx, log = _planted(tmp_path, "failed_removal", rank=0)
    d = ctx.target / "d"
    d.mkdir()
    fd = os.open(d, os.O_RDONLY)
    try:
        remove(d)
        with pytest.raises(OSError) as raised:
            scenario.run_phase(
                _Phase("p", lambda: os.unlink("f", dir_fd=fd)), ctx, 0, 0
            )
    finally:
        os.close(fd)
    assert (raised.value.errno, log.read_text()) == (errno.EIO, f"{d / 'f'}\n")


@pytest.mark.usefixtures("restored")
def test_failed_removal_raises_the_readlink_error_of_a_dir_fd_with_no_link(
    tmp_path: Path,
) -> None:
    """An unlink relative to a directory fd whose /proc/self/fd link cannot be read
    raises the readlink's error before the call and logs no path, so
    `failed_removal` never joins a name to an empty path."""
    scenario, ctx, log = _planted(tmp_path, "failed_removal", rank=0)
    with pytest.raises(FileNotFoundError) as raised:
        scenario.run_phase(_Phase("p", lambda: os.unlink("f", dir_fd=-1)), ctx, 0, 0)
    assert (raised.value.filename, log.read_text()) == ("/proc/self/fd/-1", "")


@pytest.mark.parametrize(
    "remove",
    [
        pytest.param(lambda path: None, id="kept"),
        pytest.param(_replace, id="replaced"),
        pytest.param(os.unlink, id="unlinked"),
    ],
)
@pytest.mark.usefixtures("restored")
def test_lost_load_names_a_torch_load_through_fdopen_by_the_path_the_file_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remove: Callable[[Path], object]
) -> None:
    """`lost_load` zeroes the tensors of a `torch.load` through `os.fdopen` and names
    the file by the path it had, also when a rename replaced it or an unlink
    removed it after the open."""
    torch = pytest.importorskip("torch")
    from torch.distributed.checkpoint import state_dict_loader

    monkeypatch.setattr(torch, "load", torch.load)
    monkeypatch.setattr(
        state_dict_loader, "_load_state_dict", state_dict_loader._load_state_dict
    )
    scenario, ctx, log = _planted(tmp_path, "lost_load", rank=0)
    path = ctx.target / "ckpt.pt"
    torch.save({"w": torch.ones(2)}, path)
    loaded: list[object] = []

    def load_after_removal() -> None:
        with os.fdopen(os.open(path, os.O_RDONLY), "rb") as f:
            remove(path)
            loaded.append(torch.load(f)["w"].tolist())

    scenario.run_phase(_Phase("p", load_after_removal), ctx, 0, 0)
    assert (loaded, log.read_text()) == ([[0.0, 0.0]], f"{path}\n")


def test_only_fd_link_reads_a_proc_fd_link() -> None:
    """Only `_fd_link` holds a /proc/self/fd string in the fault tool, so every plant
    names a file by the path it had, without the marker that /proc adds once that
    path is gone."""
    tree = ast.parse(Path(fault_matrix.__file__).read_text())
    sites: set[str] = set()

    def walk(node: ast.AST, names: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                walk(child, [*names, child.name])
                continue
            if (
                isinstance(child, ast.Constant)
                and isinstance(child.value, str)
                and "/proc/self/fd" in child.value
            ):
                sites.add(".".join(names))
            walk(child, names)

    walk(tree, [])
    assert sites == {"_fd_link"}


_TRANSFERS: dict[str, Callable[[int, int], int]] = {
    "read": lambda fd, n: len(os.read(fd, n)),
    "pread": lambda fd, n: len(os.pread(fd, n, 0)),
    "readv": lambda fd, n: os.readv(fd, [bytearray(n - n // 2), bytearray(n // 2)]),
    "write": lambda fd, n: os.write(fd, b"x" * n),
    "pwrite": lambda fd, n: os.pwrite(fd, b"x" * n, 0),
    "writev": lambda fd, n: os.writev(fd, [b"x" * (n - n // 2), b"y" * (n // 2)]),
}


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("call", list(_TRANSFERS))
def test_short_transfer_cuts_rank_0s_first_transfer(tmp_path: Path, call: str) -> None:
    """`short_transfer` lets a 1-byte call through, cuts rank 0's first call of 2
    bytes or more under the target in a phase to half its bytes, logs its path,
    and lets every later call move all its bytes."""
    scenario, ctx, log = _planted(tmp_path, "short_transfer", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"ABCDEFGH")
    moved: list[int] = []

    def transfers() -> None:
        for n in (1, 8, 8):
            fd = os.open(path, os.O_RDWR)
            try:
                moved.append(_TRANSFERS[call](fd, n))
            finally:
                os.close(fd)

    scenario.run_phase(_Phase("p", transfers), ctx, 0, 0)
    assert (moved, log.read_text()) == ([1, 4, 8], f"{path}\n")


@pytest.mark.parametrize(
    "remove",
    [pytest.param(_replace, id="replaced"), pytest.param(os.unlink, id="unlinked")],
)
@pytest.mark.usefixtures("restored")
def test_short_transfer_names_a_file_gone_after_its_open_by_the_path_it_had(
    tmp_path: Path, remove: Callable[[Path], object]
) -> None:
    """`short_transfer` names a write to a file that a rename replaced, or an
    unlink removed, after its open by the path the file had."""
    scenario, ctx, log = _planted(tmp_path, "short_transfer", rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"ABCDEFGH")
    moved: list[int] = []

    def write_after_removal() -> None:
        fd = os.open(path, os.O_WRONLY)
        try:
            remove(path)
            moved.append(os.write(fd, b"x" * 8))
        finally:
            os.close(fd)

    scenario.run_phase(_Phase("p", write_after_removal), ctx, 0, 0)
    assert (moved, log.read_text()) == ([4], f"{path}\n")


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("call", ["read", "pread", "readv"])
def test_short_transfer_cuts_only_a_read_it_shortens(tmp_path: Path, call: str) -> None:
    """A read of 8 bytes at end of file moves no bytes, cut or not, and one from a
    file of 3 bytes moves 3 when cut to 4, so `short_transfer` lets the first
    through, cuts the second to half the bytes it would move, and lets the third
    move all 3."""
    scenario, ctx, log = _planted(tmp_path, "short_transfer", rank=0)
    empty, short = ctx.target / "empty", ctx.target / "short"
    empty.write_bytes(b"")
    short.write_bytes(b"ABC")
    moved: list[int] = []

    def transfers() -> None:
        for path in (empty, short, short):
            fd = os.open(path, os.O_RDWR)
            try:
                moved.append(_TRANSFERS[call](fd, 8))
            finally:
                os.close(fd)

    scenario.run_phase(_Phase("p", transfers), ctx, 0, 0)
    assert (moved, log.read_text()) == ([0, 1, 3], f"{short}\n")


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("call", ["read", "readv", "pread"])
def test_short_transfer_counts_a_read_from_its_offset(
    tmp_path: Path, call: str
) -> None:
    """`short_transfer` counts the bytes a read would move from where it starts, the
    file offset for `read` and `readv` and the given offset for `pread`, so it lets
    an 8-byte read at the end of a file of 3 bytes through and cuts the next, at
    offset 8 of a file of 10 bytes, to 1 byte."""
    scenario, ctx, log = _planted(tmp_path, "short_transfer", rank=0)
    short, long = ctx.target / "short", ctx.target / "long"
    short.write_bytes(b"ABC")
    long.write_bytes(b"0123456789")
    moved: list[int] = []

    def transfers() -> None:
        for path, offset in ((short, 3), (long, 8)):
            fd = os.open(path, os.O_RDONLY)
            try:
                if call == "pread":
                    moved.append(len(os.pread(fd, 8, offset)))
                else:
                    os.lseek(fd, offset, os.SEEK_SET)
                    moved.append(_TRANSFERS[call](fd, 8))
            finally:
                os.close(fd)

    scenario.run_phase(_Phase("p", transfers), ctx, 0, 0)
    assert (moved, log.read_text()) == ([0, 1], f"{long}\n")


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("fault", ["short_read", "short_transfer"])
@pytest.mark.parametrize("call", ["read", "pread", "readv"])
def test_a_read_is_cut_to_half_the_bytes_it_would_move(
    tmp_path: Path, fault: str, call: str
) -> None:
    """A read moves the bytes it asks for, or the bytes left from where it starts
    when fewer. So `short_read` and `short_transfer` let an 8-byte read at offset 7
    of a file of 8 bytes move its 1 byte, since 0 bytes would mean end of file,
    and cut the next read, of 4 bytes at offset 0, to 2."""
    scenario, ctx, log = _planted(tmp_path, fault, rank=0)
    path = ctx.target / "f"
    path.write_bytes(b"01234567")
    moved: list[int] = []

    def reads() -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            for offset, asked in ((7, 8), (0, 4)):
                if call == "pread":
                    moved.append(len(os.pread(fd, asked, offset)))
                else:
                    os.lseek(fd, offset, os.SEEK_SET)
                    moved.append(_TRANSFERS[call](fd, asked))
        finally:
            os.close(fd)

    scenario.run_phase(_Phase("p", reads), ctx, 0, 0)
    assert (moved, log.read_text()) == ([1, 2], f"{path}\n")


def _ok_run(seen: list[tuple[str | None, dict[str, Any]]]) -> Any:
    """A `smoke.run` whose runs all end ok, each noted in `seen` with its fault and
    params."""

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        seen.append((env.get(fault_matrix.FAULT_ENV), json.loads(params.read_text())))
        return {"status": "ok", "error": None}, 0, ""

    return run


def test_fault_params_are_valid_over_every_row() -> None:
    """The params that `Place.params` gives a fault are valid over each row of its
    benchmark, mode rows included, so the runs that set them write a record."""
    rows = json.loads(smoke.PARAMS.read_text())
    for name, cells in fault_matrix.load().items():
        if isinstance(cells, Elsewhere):
            continue
        scenario = smoke.scenario_of(name)
        cls = load_scenario(scenario)
        for fault in fault_matrix.PLACES.get(scenario, fault_matrix.Place()).params:
            params = fault_matrix._row(rows[name], name, fault)
            validate_model(cls.Params, params, f"params of {name} for {fault}")


def test_a_fault_with_params_runs_after_a_clean_run_with_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fault that `Place.params` gives params runs with them over the smoke row,
    after a clean run with the same params, and every other run keeps the row."""
    place = fault_matrix.Place(params={"failed_removal": {"lock_kind": "excl_file"}})
    monkeypatch.setitem(fault_matrix.PLACES, "data.write", place)
    seen: list[tuple[str | None, dict[str, Any]]] = []
    na = {f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS}
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": na})
    monkeypatch.setattr(smoke, "run", _ok_run(seen))
    assert fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"]) == 0
    row = json.loads(smoke.PARAMS.read_text())["data.write"]
    excl = {**row, "lock_kind": "excl_file"}
    assert seen[:2] == [(None, row), (None, excl)]
    assert [p for f, p in seen if f == "failed_removal"] == [excl]
    assert all(p == row for f, p in seen[2:] if f != "failed_removal")
    labels = [line.split()[1] for line in capsys.readouterr().out.splitlines()]
    assert labels[:2] == ["clean", "clean+failed_removal"]
    assert (tmp_path / "data.write" / "clean+failed_removal" / "params.json").exists()


@pytest.mark.parametrize("fault", [None, "foreign_entry", "failed_removal"])
def test_a_run_that_writes_no_record_fails_its_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | None,
) -> None:
    """A run that ends without a record and was not killed at its limit fails its
    cell, the clean run's and an `n/a` cell's alike, so no run passes unseen
    because it never wrote what it would be judged by."""

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any] | None, int, str]:
        if env.get(fault_matrix.FAULT_ENV) == fault:
            return None, 4, "exit 4, 0 records\n"
        return {"status": "ok", "error": None}, 0, ""

    na = {f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS}
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": na})
    monkeypatch.setattr(smoke, "run", run)
    assert fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"]) == 1
    rows = {
        row.split()[1]: row.split(maxsplit=4)[4]
        for row in capsys.readouterr().out.splitlines()
        if row.startswith("data.write ")
    }
    assert rows[fault or "clean"] == "the run wrote no single record"


@pytest.mark.parametrize(
    ("only", "message"),
    [
        pytest.param(
            "data.wirte",
            "--only names data.wirte, which has no row in the matrix",
            id="typo",
        ),
        pytest.param(
            "workflow.git_clone@nope",
            "--only names workflow.git_clone@nope, which has no row in the matrix",
            id="mode-row-missing",
        ),
        pytest.param(
            "selftest.sleep",
            "--only names selftest.sleep, whose faults run elsewhere",
            id="elsewhere",
        ),
    ],
)
def test_only_refuses_a_benchmark_it_would_not_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    only: str,
    message: str,
) -> None:
    """`--only` with a name that selects no run exits 2 before any run, rather than
    report 0 failed runs of nothing."""
    runs: list[str] = []
    monkeypatch.setattr(smoke, "run", lambda name, *_: runs.append(name))
    with pytest.raises(SystemExit) as stop:
        fault_matrix.main(
            ["--out", str(tmp_path), "--only", "data.write", "--only", only]
        )
    assert (stop.value.code, runs) == (2, [])
    assert capsys.readouterr().err.splitlines()[-1].endswith(message)


def test_late_reaches_every_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs: list[str | None] = []

    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        envs.append(env.get(fault_matrix.LATE_ENV))
        return {"status": "ok", "error": None}, 0, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    cells["estale"] = MISSED_OK
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    fault_matrix.main(["--out", str(tmp_path), "--late", "others", "--jobs", "1"])
    assert envs == ["others"] * 15


def test_a_mode_row_runs_its_scenario_with_its_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mode row runs the scenario before its `@` with the row's params, and keeps
    its runs under its own name: the clean run, the cells that are not `n/a`, its
    `n/a` call faults and stored faults in directory entries, and the five
    compound faults of its caught `corrupt_byte`."""
    ran: list[tuple[str, Any, str]] = []

    def run(
        name: str, params: Path, target: Path, records: Path, *_: Any
    ) -> tuple[dict[str, Any], int, str]:
        ran.append((name, json.loads(params.read_text()), records.parents[1].name))
        return {"status": "ok", "error": None}, 0, ""

    monkeypatch.setattr(smoke, "run", run)
    row = "workflow.git_clone@status"
    fault_matrix.main(["--out", str(tmp_path), "--only", row, "--jobs", "1"])
    params = json.loads(smoke.PARAMS.read_text())[row]
    assert ran == [("workflow.git_clone", params, row)] * 24


@pytest.mark.parametrize(
    ("late", "rank", "slept"),
    [
        ("lead", "0", [fault_matrix.LATE_S]),
        ("lead", "1", []),
        ("others", "0", []),
        ("others", "1", [fault_matrix.LATE_S]),
        (None, "1", []),
    ],
)
def test_late_starts_each_phase_late_on_the_ranks_it_names(
    monkeypatch: pytest.MonkeyPatch, late: str | None, rank: str, slept: list[float]
) -> None:
    class Scenario:
        def run_phase(self) -> None:
            pass

    naps: list[float] = []
    monkeypatch.setattr(fault_matrix, "load_scenario", lambda name: Scenario)
    monkeypatch.setattr(fault_matrix, "prism_main", lambda argv: Scenario().run_phase())
    monkeypatch.setattr(time, "sleep", naps.append)
    monkeypatch.setenv("PRISM_RANK", rank)
    monkeypatch.delenv(fault_matrix.FAULT_ENV, raising=False)
    if late is None:
        monkeypatch.delenv(fault_matrix.LATE_ENV, raising=False)
    else:
        monkeypatch.setenv(fault_matrix.LATE_ENV, late)
    fault_matrix.rank_main(["run", "selftest.sleep"])
    assert naps == slept


VM_MISSED = NotCaught(
    outcome="not_caught", status="failed", kind=ErrorKind.VERIFY_MISMATCH, reason="r"
)
LATER = "/t/d0/f1"
NAMED_WITH_LATER = f"{BROKEN} differs; also failed, scenario_error: EIO {LATER!r}"
EIO_ELSEWHERE = f"{BROKEN} differs; also failed, scenario_error: EIO '/t/d0/f10'"
EMFILE_ON_BROKEN = f"[Errno 24] Too many open files: {BROKEN!r}"


@pytest.mark.parametrize(
    ("cell", "runs"),
    [
        pytest.param(CAUGHT, True, id="caught-mismatch"),
        pytest.param(VM_MISSED, True, id="unnamed-mismatch"),
        pytest.param(
            Caught(outcome="caught", kind=ErrorKind.SCENARIO_ERROR), False, id="error"
        ),
        pytest.param(MISSED_FAILED, False, id="unnamed-error"),
        pytest.param(MISSED_OK, False, id="gap"),
        pytest.param(NotApplicable(outcome="n/a", reason="r"), False, id="n/a"),
    ],
)
def test_a_compound_runs_where_its_defect_ends_verify_mismatch(
    cell: Cell, runs: bool
) -> None:
    """A compound fault runs on a benchmark whose cell of its defect ends
    `verify_mismatch`, and must end as that cell, whatever the other cells."""
    cells: dict[str, Cell] = {f: MISSED_OK for f in FAULTS}
    cells["corrupt_byte"] = cells["foreign_entry"] = cell
    assert {
        n: fault_matrix.compound_cell(cells, n) for n in fault_matrix.COMPOUNDS
    } == {n: cell if runs else None for n in fault_matrix.COMPOUNDS}


@pytest.mark.parametrize(
    ("cell", "record", "later", "fires", "problem"),
    [
        pytest.param(
            CAUGHT,
            _record(
                "failed",
                "verify_mismatch",
                f"{BROKEN} differs; also failed, scenario_error: EIO {LATER!r}",
            ),
            [LATER],
            True,
            "",
            id="kept-with-the-later-error",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [LATER],
            True,
            f"the error drops the later error at {LATER}: '{BROKEN} differs'",
            id="kept-without-the-later-error",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} and {LATER} differ"),
            [LATER],
            True,
            f"the error drops the later error at {LATER}: "
            f"'{BROKEN} and {LATER} differ'",
            id="later-path-named-without-its-errno",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", EIO_ELSEWHERE),
            [LATER],
            True,
            f"the error drops the later error at {LATER}: {EIO_ELSEWHERE!r}",
            id="errno-on-another-path",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "scenario_error", f"EIO {LATER!r}"),
            [LATER],
            True,
            "not caught (scenario_error), the matrix says caught (verify_mismatch): "
            f'failed, "EIO {LATER!r}"',
            id="lost",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [],
            False,
            "",
            id="no-later-call-listed",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [],
            True,
            "the later error never fired, so the run proves nothing past its "
            "defect, and compound_uncovered.json does not list it",
            id="no-later-call-unlisted",
        ),
        pytest.param(
            CAUGHT,
            _record(
                "failed",
                "verify_mismatch",
                f"{BROKEN} differs; also failed, scenario_error: EIO {LATER!r}",
            ),
            [LATER],
            False,
            "",
            id="fired-though-listed",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [LATER],
            False,
            f"the error drops the later error at {LATER}: '{BROKEN} differs'",
            id="fired-though-listed-dropped",
        ),
        pytest.param(
            VM_MISSED,
            _record("failed", "verify_mismatch", f"1 extra in /t/d0; EIO {LATER}"),
            [LATER],
            True,
            "",
            id="unnamed-kept",
        ),
        pytest.param(
            CAUGHT,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            ["/t/d0/.later.1"],
            True,
            f"the error drops the later error at /t/d0/.later.1: '{BROKEN} differs'",
            id="kept-without-the-harness-later-error",
        ),
        pytest.param(
            VM_MISSED,
            _record("failed", "verify_mismatch", f"{BROKEN} differs"),
            [],
            False,
            "caught (verify_mismatch), the matrix says not caught (verify_mismatch): "
            f"failed, '{BROKEN} differs'",
            id="unnamed-cell-named-unfired",
        ),
        pytest.param(
            VM_MISSED,
            _record("failed", "verify_mismatch", NAMED_WITH_LATER),
            [LATER],
            True,
            "caught (verify_mismatch), the matrix says not caught (verify_mismatch): "
            f"failed, {NAMED_WITH_LATER!r}",
            id="unnamed-cell-named-later-elsewhere",
        ),
        pytest.param(
            VM_MISSED,
            _record("failed", "scenario_error", EMFILE_ON_BROKEN),
            [BROKEN],
            True,
            "caught (scenario_error), the matrix says not caught (verify_mismatch): "
            f"failed, {EMFILE_ON_BROKEN!r}",
            id="unnamed-cell-ended-by-the-later-error",
        ),
    ],
)
def test_compound_verdict(
    cell: Cell, record: dict[str, Any], later: list[str], fires: bool, problem: str
) -> None:
    got = fault_matrix.compound_verdict(cell, record, [BROKEN], later, fires)
    assert got == problem


@pytest.mark.parametrize(
    ("cell", "message", "problem"),
    [
        pytest.param(
            CAUGHT,
            f"{BROKEN} differs",
            f"the error drops the later error at {BROKEN}: '{BROKEN} differs'",
            id="dropped",
        ),
        pytest.param(
            CAUGHT,
            f"{BROKEN} differs; also failed, scenario_error: [Errno 24] Too many "
            f"open files: {BROKEN!r}",
            "",
            id="kept-in-words",
        ),
        pytest.param(
            CAUGHT,
            f"{BROKEN} differs; also failed, scenario_error: open of {BROKEN} "
            "raised EMFILE: the client ran out of file descriptors",
            "",
            id="kept-by-name",
        ),
        pytest.param(
            VM_MISSED, f"1 extra; EMFILE {BROKEN}", "", id="unnamed-cell-kept"
        ),
        pytest.param(
            VM_MISSED,
            f"1 extra; {BROKEN}",
            f"the error drops the later error at {BROKEN}: '1 extra; {BROKEN}'",
            id="unnamed-cell-dropped",
        ),
    ],
)
def test_a_later_error_on_the_broken_file_needs_its_errno(
    cell: Cell, message: str, problem: str
) -> None:
    """EMFILE on a new open of the broken file names the path that the mismatch
    names too, so a fired run keeps its later error only when its message also
    names EMFILE, by name or in words."""
    record = _record("failed", "verify_mismatch", message)
    run = fault_matrix._Run(
        1.0, record, 4, "", [BROKEN], True, False, [], later=(BROKEN,)
    )
    got = fault_matrix._problem("x", "corrupt_byte+phase_emfile", cell, run, None)
    assert got == problem


FOREIGN_SEEN = "/t/pair0/.nfs000000000001 is not a name any round created"
FOREIGN_LISTED = (
    "rank 0 expected 100 entries in /t/rank-00000: 0 missing [], 1 unexpected "
    "['.nfs000000000001']"
)


@pytest.mark.parametrize(
    ("cell", "directory", "message", "problem"),
    [
        pytest.param(
            CAUGHT,
            "/t/pair0",
            f"{FOREIGN_SEEN}; listdir of /t/pair0 raised EIO",
            "",
            id="kept",
        ),
        pytest.param(
            CAUGHT,
            "/t/pair0",
            FOREIGN_SEEN,
            f"the error drops the later error at /t/pair0: {FOREIGN_SEEN!r}",
            id="dropped",
        ),
        pytest.param(
            VM_MISSED,
            "/t/rank-00000",
            f"{FOREIGN_LISTED}; verify faults: listdir EIO 1, first verify: listdir of "
            "/t/rank-00000 raised EIO; 100 of 100 entries checked",
            "",
            id="unnamed-cell-kept",
        ),
        pytest.param(
            VM_MISSED,
            "/t/rank-00000",
            f"{FOREIGN_LISTED}; 100 of 100 entries checked",
            "the error drops the later error at /t/rank-00000: "
            f'"{FOREIGN_LISTED}; 100 of 100 entries checked"',
            id="unnamed-cell-dropped",
        ),
    ],
)
def test_a_later_error_on_the_listed_directory_needs_its_errno(
    cell: Cell, directory: str, message: str, problem: str
) -> None:
    """`foreign_entry+eio` breaks the next step of the listing that named the
    planted entry, so its EIO names the directory that holds the entry, which the
    mismatch names too, as in these messages of `coord.visibility` and
    `metadata.list` runs. So a fired run keeps its later error only when its
    message also names EIO."""
    record = _record("failed", "verify_mismatch", message)
    entry = f"{directory}/.nfs000000000001"
    run = fault_matrix._Run(
        1.0, record, 4, "", [entry], True, False, [], later=(directory,)
    )
    got = fault_matrix._problem("x", "foreign_entry+eio", cell, run, None)
    assert got == problem


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        pytest.param(4, "", id="rank-0-code"),
        pytest.param(137, "", id="killed-peer-code"),
        pytest.param(
            0, "prism launch exited 0, where the record's end gives exit 4", id="0"
        ),
        pytest.param(
            70, "prism launch exited 70, where the record's end gives exit 4", id="70"
        ),
    ],
)
def test_a_rank_loss_run_exits_as_rank_0_or_its_killed_peer_gives(
    code: int, problem: str
) -> None:
    """`prism launch` exits with rank 0's code when it is not 0, else with 128 +
    SIGKILL for the peer that the fault killed, so a fired rank-loss run whose
    record ends `verify_mismatch` passes exit 4 or 137 and fails any other."""
    message = f"{BROKEN} differs; rank 1 also failed, rank_lost: lost rank 1"
    record = _record("failed", "verify_mismatch", message)
    later = ("lost rank 1",)
    run = fault_matrix._Run(
        1.0, record, code, "", [BROKEN], True, False, [], later=later
    )
    got = fault_matrix._problem("x", "corrupt_byte+verify_rank_lost", CAUGHT, run, None)
    assert got == problem


@pytest.mark.parametrize(
    ("message", "problem"),
    [
        pytest.param(
            f"{BROKEN} differs; rank 1 also failed, rank_lost: lost rank 1",
            "",
            id="kept",
        ),
        pytest.param(
            f"{BROKEN} differs",
            f"the error drops the later error at lost rank 1: '{BROKEN} differs'",
            id="dropped",
        ),
    ],
)
@pytest.mark.parametrize("code", [4, 128 + signal.SIGKILL])
def test_a_rank_loss_run_keeps_the_lost_rank_in_its_error(
    message: str, problem: str, code: int
) -> None:
    """The later error of a rank-loss compound is the loss of a peer, which has
    no errno, so only `lost rank 1` in the message shows that the record kept
    it, whether the launcher exits as rank 0 or as the peer the fault killed."""
    record = _record("failed", "verify_mismatch", message)
    later = ("lost rank 1",)
    run = fault_matrix._Run(
        1.0, record, code, "", [BROKEN], True, False, [], later=later
    )
    got = fault_matrix._problem("x", "corrupt_byte+verify_rank_lost", CAUGHT, run, None)
    assert got == problem


@pytest.mark.parametrize(
    ("fault", "message", "later"),
    [
        pytest.param("corrupt_byte+eio", NAMED_WITH_LATER, (LATER,), id="no-rank-loss"),
        pytest.param(
            "corrupt_byte+verify_rank_lost",
            f"{BROKEN} differs",
            (),
            id="rank-loss-unfired",
        ),
    ],
)
def test_a_run_that_killed_no_peer_fails_exit_137(
    fault: str, message: str, later: tuple[str, ...]
) -> None:
    """Exit 137 is the code `prism launch` gives for the peer that a rank-loss
    fault killed, so a run that killed no peer fails it: a run of another
    compound, or a listed rank-loss run whose loss never fired."""
    record = _record("failed", "verify_mismatch", message)
    run = fault_matrix._Run(
        1.0, record, 137, "", [BROKEN], True, False, [], later=later
    )
    got = fault_matrix._problem("x", fault, CAUGHT, run, None, fires=False)
    assert got == "prism launch exited 137, where the record's end gives exit 4"


@pytest.mark.parametrize(
    ("fault", "message", "later", "code"),
    [
        pytest.param("corrupt_byte+eio", NAMED_WITH_LATER, (LATER,), 4, id="eio"),
        pytest.param(
            "corrupt_byte+verify_rank_lost",
            f"{BROKEN} differs; rank 1 also failed, rank_lost: lost rank 1",
            ("lost rank 1",),
            128 + signal.SIGKILL,
            id="rank-loss-killed-peer-code",
        ),
    ],
)
def test_a_compound_run_fails_on_its_healthy_retry(
    fault: str, message: str, later: tuple[str, ...], code: int
) -> None:
    """A fired run that keeps its later error and exits as its record gives, or
    as the peer a rank-loss fault killed, still fails with what its healthy
    retry went wrong on."""
    record = _record("failed", "verify_mismatch", message)
    run = fault_matrix._Run(
        1.0,
        record,
        code,
        "",
        [BROKEN],
        True,
        False,
        [],
        later=later,
        retried="the healthy retry ended failed",
    )
    got = fault_matrix._problem("x", fault, CAUGHT, run, None)
    assert got == "the healthy retry ended failed"


def test_checked_in_uncovered_runs_are_runs_of_their_compound() -> None:
    """Each run that the checked-in list calls uncovered is one that the tool
    makes, so the list never hides a run behind a name that never runs."""
    matrix = fault_matrix.load()
    for fault, names in LOAD_UNCOVERED().items():
        for name in names:
            cells = matrix[name]
            assert not isinstance(cells, Elsewhere), (fault, name)
            assert fault_matrix.compound_cell(cells, fault) is not None, (fault, name)


@pytest.mark.parametrize(
    ("doc", "error"),
    [
        pytest.param(
            {"corrupt_byte+nope": []}, "names unknown corrupt_byte+nope", id="unknown"
        ),
        pytest.param(
            {"corrupt_byte+eio": ["data.write", "data.read"]},
            "corrupt_byte+eio: list each benchmark once, sorted",
            id="unsorted",
        ),
        pytest.param(
            {"corrupt_byte+eio": ["data.read", "data.read"]},
            "corrupt_byte+eio: list each benchmark once, sorted",
            id="twice",
        ),
        pytest.param(
            {"corrupt_byte+eio": ["nope.x"]},
            "corrupt_byte+eio names unregistered nope.x",
            id="unregistered",
        ),
    ],
)
def test_load_uncovered_refuses_a_bad_list(
    tmp_path: Path, doc: dict[str, list[str]], error: str
) -> None:
    path = tmp_path / "compound_uncovered.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=re.escape(error)):
        LOAD_UNCOVERED(path)


def test_load_uncovered_gives_every_compound_a_set(tmp_path: Path) -> None:
    path = tmp_path / "compound_uncovered.json"
    path.write_text(json.dumps({"corrupt_byte+eio": ["data.read"]}))
    got = LOAD_UNCOVERED(path)
    assert got == {
        f: frozenset({"data.read"} if f == "corrupt_byte+eio" else ())
        for f in fault_matrix.COMPOUNDS
    }


def test_a_compound_takes_the_params_of_its_defect() -> None:
    assert fault_matrix._row({"a": 1}, "data.read", "foreign_entry+eio") == {
        "a": 1,
        "list": True,
    }


def test_compound_runs_follow_their_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool runs each compound fault whose defect's cell ends
    `verify_mismatch`, here those of `corrupt_byte` only."""
    faults: list[str | None] = []

    def run(*args: Any) -> tuple[dict[str, Any], int, str]:
        faults.append(args[5].get(fault_matrix.FAULT_ENV))
        return {"status": "ok", "error": None}, 0, ""

    cells: dict[str, Cell] = {f: MISSED_OK for f in FAULTS}
    cells["corrupt_byte"] = CAUGHT
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"])
    assert faults[-5:] == [
        "corrupt_byte+eio",
        "corrupt_byte+phase_emfile",
        "corrupt_byte+peer_eio",
        "corrupt_byte+phase_rank_lost",
        "corrupt_byte+verify_rank_lost",
    ]


def _two_files(ctx: _Ctx) -> tuple[Path, Path]:
    f0, f1 = ctx.target / "f0", ctx.target / "f1"
    f0.write_bytes(b"abcd")
    f1.write_bytes(b"efgh")
    return f0, f1


@pytest.mark.usefixtures("restored")
def test_corrupt_byte_eio_breaks_the_next_read_after_verify_read_the_file(
    tmp_path: Path,
) -> None:
    """A phase's reads of the broken file arm nothing, since a phase may only copy
    what verify judges. In verify a read of another file passes before the read of
    the broken file and raises EIO after it, once, naming that file."""
    scenario, ctx, _ = _planted(tmp_path, "corrupt_byte+eio", rank=0)
    f0, f1 = _two_files(ctx)
    scenario.run_phase(
        _Phase("p", lambda: (f0.read_bytes(), f1.read_bytes())), ctx, 0, 0
    )
    reads: list[bytes] = []

    def verify() -> None:
        reads.extend((f1.read_bytes(), f0.read_bytes()))
        f1.read_bytes()

    with pytest.raises(OSError) as raised:
        scenario.verify(ctx, verify)
    assert (reads, raised.value.errno, raised.value.filename) == (
        [b"efgh", b"ab" + bytes([ord("c") ^ 0xFF]) + b"d"],
        errno.EIO,
        str(f1),
    )
    assert (tmp_path / "later").read_text() == f"{f1}\n"
    assert f1.read_bytes() == b"efgh"


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("lister", ["scandir", "listdir"])
def test_foreign_entry_eio_breaks_the_step_after_the_listing_named_it(
    tmp_path: Path, lister: str
) -> None:
    """In verify, once a listing has named the planted entry, the next step of a
    scandir, or the next stat after a listdir, raises EIO, though the same stat
    passed before the listing."""
    scenario, ctx, _ = _planted(tmp_path, "foreign_entry+eio", rank=0)
    leaf = ctx.target / "d"
    leaf.mkdir()
    (leaf / "f").write_bytes(b"x")

    def verify() -> None:
        os.stat(leaf / "f")
        if lister == "scandir":
            with os.scandir(leaf) as entries:
                for _ in entries:
                    pass
        else:
            assert fault_matrix.FOREIGN in os.listdir(leaf)
            os.stat(leaf / "f")

    with pytest.raises(OSError) as raised:
        scenario.verify(ctx, verify)
    broke = leaf if lister == "scandir" else leaf / "f"
    assert (raised.value.errno, (tmp_path / "later").read_text()) == (
        errno.EIO,
        f"{broke}\n",
    )


@pytest.mark.skipif(sys.platform != "linux", reason="inotify(7) is Linux only")
@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize(
    ("reader", "raises"),
    [
        pytest.param("rank 0", True, id="another-rank-read-it"),
        pytest.param("child", True, id="a-child-read-it"),
        pytest.param("rank 1", False, id="this-rank-read-it"),
        pytest.param(None, False, id="nobody-read-it"),
    ],
)
def test_peer_eio_ends_the_stage_of_a_rank_that_did_not_read_the_defect(
    tmp_path: Path, reader: str | None, raises: bool
) -> None:
    """On rank 1, a verify that returns raises EIO naming `.later.1` under the
    target, a path no benchmark makes, once rank 0 has ended verify, when rank 0
    read the broken file there or a child process read it, but not when rank 1
    read it itself or nobody did. A record that names only the broken file then
    drops the later error."""
    scenario, ctx, log = _planted(tmp_path, "corrupt_byte+peer_eio", rank=1)
    f0, _ = _two_files(ctx)
    log.write_text(f"{f0}\n")
    (tmp_path / "done.verify.1.0").touch()
    if reader == "rank 0":
        (tmp_path / "met.verify.1.0").touch()
    reads = {
        "child": functools.partial(subprocess.run, ["cat", str(f0)], check=True),
        "rank 1": f0.read_bytes,
    }
    call = functools.partial(scenario.verify, ctx, reads.get(reader or ""))
    if raises:
        with pytest.raises(OSError) as raised:
            call()
        sentinel = str(ctx.target / ".later.1")
        assert (raised.value.errno, raised.value.filename) == (errno.EIO, sentinel)
        later = (tmp_path / "later").read_text()
        assert later == f"{sentinel}\n"
        record = _record("failed", "verify_mismatch", f"{f0} differs")
        assert fault_matrix.compound_verdict(
            CAUGHT, record, [str(f0)], later.splitlines()
        ) == (f"the error drops the later error at {sentinel}: '{f0} differs'")
    else:
        call()
        assert not (tmp_path / "later").exists()


_LATER_CALLS: dict[str, Callable[[Path, int], object]] = {
    "open-write": lambda t, fd: os.open(t / "f1", os.O_WRONLY),
    "open-text": lambda t, fd: open(t / "f1", "w"),  # noqa: SIM115, the call is the test
    "write": lambda t, fd: os.write(fd, b"x"),
    "fsync": lambda t, fd: os.fsync(fd),
    "rename": lambda t, fd: os.rename(t / "f1", t / "f2"),
    "unlink": lambda t, fd: os.unlink(t / "f1"),
    "mkdir": lambda t, fd: os.mkdir(t / "d"),
    "stat": lambda t, fd: os.stat(t / "f1"),
    "listdir": lambda t, fd: os.listdir(t),
}


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize(
    ("call", "names"),
    [
        ("open-write", "f1"),
        ("open-text", "f1"),
        ("write", "f1"),
        ("fsync", "f1"),
        ("rename", "f1"),
        ("unlink", "f1"),
        ("mkdir", "d"),
        ("stat", "f1"),
        ("listdir", ""),
    ],
)
def test_corrupt_byte_eio_breaks_any_later_file_call(
    tmp_path: Path, call: str, names: str
) -> None:
    """After verify read the broken file, a stat of that file still passes, and
    the next file call that can fail on another path raises EIO naming it, though
    the fd it uses was opened before the read."""
    scenario, ctx, _ = _planted(tmp_path, "corrupt_byte+eio", rank=0)
    f0, f1 = _two_files(ctx)
    broke = str(ctx.target / names) if names else str(ctx.target)

    def verify() -> None:
        fd = os.open(f1, os.O_WRONLY)
        try:
            f0.read_bytes()
            os.stat(f0)
            _LATER_CALLS[call](ctx.target, fd)
        finally:
            os.close(fd)

    with pytest.raises(OSError) as raised:
        scenario.verify(ctx, verify)
    assert (raised.value.errno, raised.value.filename) == (errno.EIO, broke)
    assert (tmp_path / "later").read_text() == f"{broke}\n"


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize(
    ("fault", "rank", "dies"),
    [
        pytest.param("corrupt_byte+verify_rank_lost", 1, True, id="peer-dies"),
        pytest.param("corrupt_byte+verify_rank_lost", 0, False, id="rank-0-lives"),
        pytest.param("corrupt_byte+phase_rank_lost", 1, False, id="phase-only"),
    ],
)
def test_rank_lost_kills_a_peer_once_another_rank_met_the_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, rank: int, dies: bool
) -> None:
    """Once the other rank has met the defect in verify, a rank other than 0 sends
    itself SIGKILL before its verify ends and logs its loss as its peers word it.
    Rank 0, which writes the record, never dies, and a phase variant ignores
    verify."""
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    scenario, ctx, log = _planted(tmp_path, fault, rank=rank)
    f0, _ = _two_files(ctx)
    log.write_text(f"{f0}\n")
    other = 1 - rank
    (tmp_path / f"met.verify.1.{other}").touch()
    (tmp_path / f"done.verify.1.{other}").touch()
    scenario.verify(ctx, None)
    later = tmp_path / "later"
    assert (set(kills), later.exists() and later.read_text().splitlines()[0]) == (
        {(os.getpid(), signal.SIGKILL)} if dies else set(),
        f"lost rank {rank}" if dies else False,
    )


MISMATCH_REPORT = {
    "verdict": "fail",
    "criteria": [{"verdict": "fail", "reason": "verify mismatch"}],
}


@pytest.mark.parametrize(
    ("retry", "code", "report", "problem"),
    [
        pytest.param("ok", 0, MISMATCH_REPORT, "", id="still-fails"),
        pytest.param(
            "ok",
            0,
            {"verdict": "pass", "criteria": []},
            "the plan judged the run and its healthy retry pass, failing on nothing",
            id="retry-hides-it",
        ),
        pytest.param(
            "ok",
            0,
            {"verdict": "fail", "criteria": [{"verdict": "fail", "reason": "error"}]},
            "the plan judged the run and its healthy retry fail, failing on ['error']",
            id="fails-on-another-reason",
        ),
        pytest.param(
            "failed", 4, {}, "the healthy retry ended failed", id="retry-failed"
        ),
        pytest.param(
            "ok",
            4,
            MISMATCH_REPORT,
            "the healthy retry: prism launch exited 4, where the record's end gives "
            "exit 0",
            id="retry-launch-failed",
        ),
    ],
)
def test_a_healthy_retry_must_leave_the_plan_failing_on_the_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry: str,
    code: int,
    report: dict[str, Any],
    problem: str,
) -> None:
    """The healthy retry must end ok with the exit its record gives, and leave
    the plan failing on the verify mismatch."""
    ran: list[tuple[str, Any]] = []

    def launch(name: str, options: Any, *rest: Any) -> tuple[dict[str, Any], int, str]:
        ran.append((name, list(options)))
        return {"status": retry, "error": None}, code, ""

    monkeypatch.setattr(smoke, "launch_run", launch)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 5, json.dumps(report)
        ),
    )
    got = RETRIED("data.read", ["--job", "j"], tmp_path, [], {}, 9.0, tmp_path / "p")
    assert (got, ran) == (problem, [("data.read", ["--job", "j"])])


COMPOUND_LINE = re.compile(r"\S+ +\S+\+\S+ +[\d.]+ s ")
"""A line of `main` that ends a compound fault's run."""


@pytest.mark.parametrize("listed", [True, False])
def test_compound_runs_that_never_fire_are_uncovered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    listed: bool,
) -> None:
    """A compound run whose later error never fired ends as its defect's cell, and
    its line and the summary call it uncovered, not ok, when the list of
    uncovered runs names it, and fails when the list leaves it out."""

    def run(*args: Any) -> tuple[dict[str, Any], int, str]:
        env = args[5]
        if env.get(fault_matrix.FAULT_ENV, "").startswith("corrupt_byte"):
            Path(env[fault_matrix.LOG_ENV]).write_text(f"{BROKEN}\n")
            return _record("failed", "verify_mismatch", f"{BROKEN} differs"), 4, ""
        return {"status": "ok", "error": None}, 0, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    cells["corrupt_byte"] = CAUGHT
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    names = frozenset({"data.write"} if listed else ())
    uncovered = {fault: names for fault in fault_matrix.COMPOUNDS}
    monkeypatch.setattr(fault_matrix, "load_uncovered", lambda: uncovered)
    code = fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"])
    lines = capsys.readouterr().out.splitlines()
    ends = [line.split(" s ", 1)[1] for line in lines if COMPOUND_LINE.match(line)]
    if not listed:
        unfired = (
            "the later error never fired, so the run proves nothing past its "
            "defect, and compound_uncovered.json does not list it"
        )
        assert (code, ends, lines[-1]) == (
            1,
            [unfired] * 5,
            "fault_matrix: 5 runs failed",
        )
        return
    assert code == 0
    assert ends == [
        "uncovered, no later call",
        "uncovered, no later call",
        "uncovered, no later call",
        "uncovered, peer never died",
        "uncovered, peer never died",
    ]
    assert lines[-2:] == [
        (
            "fault_matrix: 5 of 5 compound runs uncovered, whose later error never "
            "fired, so they prove nothing past their defect"
        ),
        "fault_matrix: 0 runs failed",
    ]


@pytest.mark.usefixtures("restored")
def test_peer_eio_ends_a_phase_the_peer_names_no_read_set_for(tmp_path: Path) -> None:
    """A writer that names no read set for a phase still ends it with EIO once a
    reader met the defect there, since only the reader's checks judge its reads."""
    scenario, ctx, log = _planted(tmp_path, "corrupt_byte+peer_eio", rank=1)
    f0, _ = _two_files(ctx)
    log.write_text(f"{f0}\n")
    for kind in ("met", "done"):
        (tmp_path / f"{kind}.replace.1.0").touch()
    with pytest.raises(OSError) as raised:
        scenario.run_phase(_Phase("replace", lambda: None), ctx, 0, 0)
    sentinel = str(ctx.target / ".later.1")
    assert (raised.value.errno, raised.value.filename) == (errno.EIO, sentinel)


@pytest.mark.parametrize(
    ("listed", "fires_on", "tries", "end"),
    [
        pytest.param(False, 2, 2, "ok", id="fires-on-the-second-try"),
        pytest.param(
            False,
            3,
            2,
            "the later error never fired, so the run proves nothing past its defect, "
            "and compound_uncovered.json does not list it",
            id="never-fires",
        ),
        pytest.param(True, 2, 1, "uncovered, no later call", id="listed"),
    ],
)
def test_an_unlisted_compound_run_gets_a_second_try_to_fire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    listed: bool,
    fires_on: int,
    tries: int,
    end: str,
) -> None:
    """A compound run that the list of uncovered runs leaves out runs again when
    its later error missed, as a kill that waits on another rank can, and fails
    only when it missed on every try; a listed run gets one try."""
    ran: list[int] = []

    def run(*args: Any) -> tuple[dict[str, Any], int, str]:
        env, records = args[5], args[3]
        if env.get(fault_matrix.FAULT_ENV) != "corrupt_byte+eio":
            return {"status": "ok", "error": None}, 0, ""
        ran.append(1)
        Path(env[fault_matrix.LOG_ENV]).write_text(f"{BROKEN}\n")
        message = f"{BROKEN} differs"
        if len(ran) == fires_on:
            (records.parent / "later").write_text(f"{LATER}\n")
            message += f"; also failed, scenario_error: EIO {LATER!r}"
        return _record("failed", "verify_mismatch", message), 4, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    cells["corrupt_byte"] = CAUGHT
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    eio = fault_matrix.COMPOUNDS["corrupt_byte+eio"]
    monkeypatch.setattr(fault_matrix, "COMPOUNDS", {"corrupt_byte+eio": eio})
    monkeypatch.setattr(fault_matrix, "FIRE_TRIES", 2)
    names = frozenset({"data.write"} if listed else ())
    monkeypatch.setattr(
        fault_matrix, "load_uncovered", lambda: {"corrupt_byte+eio": names}
    )
    fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"])
    [line] = [x for x in capsys.readouterr().out.splitlines() if COMPOUND_LINE.match(x)]
    assert (len(ran), line.split(" s ", 1)[1]) == (
        tries,
        f"(later error unfired, try 2) {end}" if tries == 2 else end,
    )


@pytest.mark.parametrize(
    ("kind", "code", "end"),
    [
        pytest.param(
            "scenario_error",
            4,
            "caught (scenario_error), the matrix says caught (verify_mismatch): "
            f"failed, '{BROKEN} differs'",
            id="mismatch-lost",
        ),
        pytest.param(
            "verify_mismatch",
            0,
            "the later error never fired, so the run proves nothing past its defect, "
            "and compound_uncovered.json does not list it",
            id="exit-wrong",
        ),
    ],
)
def test_an_unfired_try_that_fails_its_cell_gets_no_second_try(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    code: int,
    end: str,
) -> None:
    """A compound try whose later error missed runs again only when it ended as
    its defect's cell says, with the exit its record gives, so a try that lost the
    mismatch or exited otherwise fails the run, though its second try would fire
    and pass."""
    ran: list[int] = []

    def run(*args: Any) -> tuple[dict[str, Any], int, str]:
        env, records = args[5], args[3]
        if env.get(fault_matrix.FAULT_ENV) != "corrupt_byte+eio":
            return {"status": "ok", "error": None}, 0, ""
        ran.append(1)
        Path(env[fault_matrix.LOG_ENV]).write_text(f"{BROKEN}\n")
        if len(ran) == 1:
            return _record("failed", kind, f"{BROKEN} differs"), code, ""
        (records.parent / "later").write_text(f"{LATER}\n")
        message = f"{BROKEN} differs; also failed, scenario_error: EIO {LATER!r}"
        return _record("failed", "verify_mismatch", message), 4, ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    cells["corrupt_byte"] = CAUGHT
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    eio = fault_matrix.COMPOUNDS["corrupt_byte+eio"]
    monkeypatch.setattr(fault_matrix, "COMPOUNDS", {"corrupt_byte+eio": eio})
    monkeypatch.setattr(fault_matrix, "FIRE_TRIES", 2)
    fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"])
    [line] = [x for x in capsys.readouterr().out.splitlines() if COMPOUND_LINE.match(x)]
    assert (len(ran), line.split(" s ", 1)[1]) == (1, end)


def test_only_a_compound_run_whose_later_error_fired_gets_a_healthy_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run whose EIO fired gets its healthy retry and plan report; the
    uncovered runs, which prove nothing, get none."""
    retried: list[str] = []

    def run(*args: Any) -> tuple[dict[str, Any], int, str]:
        fault, records = args[5].get(fault_matrix.FAULT_ENV, ""), args[3]
        if not fault.startswith("corrupt_byte"):
            return {"status": "ok", "error": None}, 0, ""
        Path(args[5][fault_matrix.LOG_ENV]).write_text(f"{BROKEN}\n")
        message = f"{BROKEN} differs"
        if fault == "corrupt_byte+eio":
            (records.parent / "later").write_text(f"{LATER}\n")
            message += f"; also failed, scenario_error: EIO {LATER!r}"
        return _record("failed", "verify_mismatch", message), 4, ""

    def retry(name: str, options: Any, work: Path, *rest: Any) -> str:
        retried.append(work.name)
        return ""

    cells: dict[str, Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in FAULTS
    }
    cells["corrupt_byte"] = CAUGHT
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(fault_matrix, "_retried", retry)
    monkeypatch.setattr(smoke, "run", run)
    uncovered = {
        fault: frozenset(() if fault == "corrupt_byte+eio" else {"data.write"})
        for fault in fault_matrix.COMPOUNDS
    }
    monkeypatch.setattr(fault_matrix, "load_uncovered", lambda: uncovered)
    assert fault_matrix.main(["--out", str(tmp_path), "--jobs", "1"]) == 0
    assert retried == ["corrupt_byte+eio"]


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize(
    ("named", "stage", "raises"),
    [
        pytest.param(True, "p", True, id="named-phase"),
        pytest.param(False, "p", False, id="unnamed-phase"),
        pytest.param(True, "verify", False, id="verify"),
    ],
)
def test_corrupt_byte_phase_emfile_breaks_the_next_call_in_a_named_phase(
    tmp_path: Path, named: bool, stage: str, raises: bool
) -> None:
    """In a phase whose reads the rank names with `read_set`, a read of the broken
    file arms EMFILE for the next open on another path in that phase, which a
    stat, taking no descriptor, passes; a phase the rank does not name, and
    verify, arm nothing."""
    scenario, ctx, _ = _planted(tmp_path, "corrupt_byte+phase_emfile", rank=0)
    f0, f1 = _two_files(ctx)
    if named:
        ctx.read_sets["p"] = [str(f0)]
    scenario.setup(ctx, None)

    def body() -> None:
        f0.read_bytes()
        os.stat(f1)
        f1.read_bytes()

    call = (
        functools.partial(scenario.run_phase, _Phase("p", body), ctx, 0, 0)
        if stage == "p"
        else functools.partial(scenario.verify, ctx, body)
    )
    if raises:
        with pytest.raises(OSError) as raised:
            call()
        assert (raised.value.errno, raised.value.filename) == (
            errno.EMFILE,
            str(f1),
        )
    else:
        call()
    later = tmp_path / "later"
    assert later.exists() == raises


@pytest.mark.usefixtures("restored")
@pytest.mark.parametrize("copies", [True, False])
def test_a_phase_that_only_copies_arms_no_rank_loss_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copies: bool
) -> None:
    """A read of the broken file in a phase that `Place.copies` names, such as the
    startup copy of `agent.session`, leaves rank 0 no marker that another rank
    met the defect, and a read that rank 1 sees only through inotify(7), as of
    a child process, kills no rank, while the same phase without `copies` does
    both."""
    place = fault_matrix.Place(copies=("p*",) if copies else ())
    monkeypatch.setitem(fault_matrix.PLACES, "test.scenario", place)
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
    fault = "corrupt_byte+phase_rank_lost"
    for rank in ("r0", "r1"):
        (tmp_path / rank).mkdir()
    reader, ctx, log = _planted(tmp_path / "r0", fault, rank=0)
    files = _two_files(ctx)
    ctx.read_sets["p1"] = [str(f) for f in files]
    reader.setup(ctx, None)
    phase = _Phase("p1", lambda: [f.read_bytes() for f in files])
    reader.run_phase(phase, ctx, 0, 0)
    assert (tmp_path / "r0" / "met.p1.1.0").exists() != copies
    peer, ctx, log = _planted(tmp_path / "r1", fault, rank=1)
    f0, _ = _two_files(ctx)
    log.write_text(f"{f0}\n")
    ctx.read_sets["p1"] = [str(f0)]
    peer.setup(ctx, None)
    (tmp_path / "r1" / "done.p1.1.0").touch()
    child = _Phase("p1", lambda: subprocess.run(["cat", str(f0)], check=True))
    peer.run_phase(child, ctx, 0, 0)
    assert kills == ([] if copies else [(os.getpid(), signal.SIGKILL)])


@pytest.mark.usefixtures("restored")
def test_a_phase_that_only_copies_arms_no_compound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named phase that `Place.copies` names, such as the startup copy of
    `agent.session`, arms nothing, though it reads the broken file."""
    monkeypatch.setitem(
        fault_matrix.PLACES, "test.scenario", fault_matrix.Place(copies=("p*",))
    )
    scenario, ctx, _ = _planted(tmp_path, "corrupt_byte+phase_emfile", rank=0)
    f0, f1 = _two_files(ctx)
    ctx.read_sets["p1"] = [str(f0)]
    scenario.setup(ctx, None)
    phase = _Phase("p1", lambda: (f0.read_bytes(), f1.read_bytes()))
    scenario.run_phase(phase, ctx, 0, 0)
    assert not (tmp_path / "later").exists()
