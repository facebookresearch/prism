# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""tools/xcheck/rename_verdict.py: each rule's outcome and reason from rename_race
documents and coord.replace records with their raw docs, the verdict files, and
the usage errors."""

import json
from pathlib import Path
from typing import Any

import pytest
from support.records import make_phase, make_record
from xcheck import rename_verdict

M = 3_000_000
STAT = {"lookup": "stat", "duration_s": 1.0, "placement": "cross_node"}
CELL = "holder=none lookup=stat placement=cross_node"
SUSPECT = [(360_000, 37), (367_342, 39), (360_000, 37)]
"""The reads and misses of each repeat of a cell that misses 113 times in
1,087,342 lookups."""


def reader(
    lookups: int = M,
    errors: dict[str, int] | None = None,
    syscall: str = "stat",
    torn: int | None = 0,
    tool: str = "rename_race",
) -> dict[str, Any]:
    return {
        "tool": tool,
        "format": 1,
        "role": "reader",
        "syscall": syscall,
        "lookups": lookups,
        "torn": torn,
        "older": None if syscall == "stat" else 0,
        "errors": errors or {},
    }


def writer(mode: str = "rename", renames: int = 9000) -> dict[str, Any]:
    """A writer of `renames` in 30 s, 300 a second by default."""
    return {
        "tool": "rename_race",
        "format": 1,
        "role": "writer",
        "mode": mode,
        "renames": renames,
        "errors": {},
        "elapsed_ns": 30 * 10**9,
    }


def miss(n: int) -> dict[str, Any]:
    return reader(errors={"stat ENOENT": n})


def docs(where: Path, groups: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Write each group's documents as `<name>-<i>.json` under `where`."""
    where.mkdir(exist_ok=True)
    paths = []
    for name, group in groups.items():
        for i, doc in enumerate(group):
            path = where / f"{name}-{i}.json"
            path.write_text(json.dumps(doc))
            paths.append(str(path))
    return paths


def record(
    where: Path,
    second: int,
    params: dict[str, Any],
    readers: list[tuple[int, int]],
    kinds: dict[str, int] | None = None,
    loop: tuple[int, int] = (4500, 15),
    version: int | None = None,
) -> Path:
    """Write a coord.replace record of `scenario_version` `version` with one
    writer, rank 0, whose loop ran `loop`'s rounds in its seconds, and one reader
    per `(reads, missing)` of `readers`, whose other kinds are `kinds`, else 0,
    with their raw docs."""
    run_id = f"coord.replace-20261110T1000{second:02d}Z-00000000"
    phase = make_phase([(0, 10**9, 0, 10)] * (1 + len(readers)), name="replace")
    r = make_record(phase, scenario="coord.replace", params=params, run_id=run_id)
    r = r.model_copy(update={"scenario_version": version})
    where.mkdir(exist_ok=True)
    (where / f"{run_id}-coord").mkdir()
    rounds, seconds = loop
    raws = [{"role": "writer", "rounds": rounds, "loop_ns": seconds * 10**9}]
    for reads, missing in readers:
        counts = {"estale": 0, "torn": 0, "older": 0, **(kinds or {})}
        raws.append(
            {"role": "reader", "reads": reads, "kinds": {"missing": missing, **counts}}
        )
    for rank, raw in enumerate(raws):
        (where / f"{run_id}-coord" / f"r{rank}-replace.json").write_text(
            json.dumps(raw)
        )
    path = where / f"{run_id}.json"
    path.write_text(r.model_dump_json())
    return path


def controls(tmp_path: Path) -> list[str]:
    """The bed controls, a renaming writer whose stat reader never missed and a
    gap writer whose reader did, as `--bed-tool` arguments."""
    bed = {"neg": [writer(), reader()], "pos": [writer("gap"), miss(812)]}
    return ["--bed-tool", *docs(tmp_path / "bed", bed)]


def clean(lookups: int = 3_100_000) -> dict[str, list[dict[str, Any]]]:
    """T1, T2, T3, T7, T8, and T9 without a miss, and T13 with its gap's misses."""
    groups = {
        name: [writer(), reader(lookups, syscall=syscall)]
        for name, syscall in (
            ("T1", "stat"),
            ("T2", "open"),
            ("T3", "read"),
            ("T7", "stat"),
            ("T8", "stat"),
            ("T9", "read"),
        )
    }
    return groups | {"T13": [writer("gap"), miss(900)]}


def verdict(
    tmp_path: Path, args: list[str], capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    """Run the script with `args` and `--json` and return its verdict, after
    checking that it wrote the same verdict to verdict.json."""
    out = tmp_path / "v"
    assert (
        rename_verdict.main(["--system", "SYS", "--out", str(out), *args, "--json"])
        == 0
    )
    doc: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert json.loads((out / "verdict.json").read_text()) == doc
    return doc


@pytest.mark.parametrize(
    ("variant", "readers", "syscall"),
    [
        (
            "T1",
            [
                reader(1_500_000, {"stat ENOENT": 200}),
                reader(1_500_000, {"stat ENOENT": 188}),
            ],
            "stat",
        ),
        ("T2", [reader(errors={"open ENOENT": 388}, syscall="open")], "open"),
        ("T3", [reader(errors={"open ENOENT": 388}, syscall="read")], "read"),
        ("T7", [miss(388)], "stat"),
        ("T8", [miss(388)], "stat"),
        ("T9", [reader(errors={"open ENOENT": 388}, syscall="read")], "read"),
        ("T10", [miss(388)], "stat"),
        (
            "T11",
            [reader(errors={"stat absent": 388}, torn=None, tool="rename_race.sh")],
            "stat",
        ),
        ("T12", [reader(errors={"open ENOENT": 388}, syscall="read")], "read"),
    ],
)
def test_reproduced(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    variant: str,
    readers: list[dict[str, Any]],
    syscall: str,
) -> None:
    """A miss of any variant without a holder or a gap reproduces, whether the C
    tool counts it as an ENOENT or the bash tool as `stat absent`, pooled over the
    variant's readers. The holder variants T4 to T6 and T13's gap miss too and never
    reproduce, and the reason gives the share that missed with its exact bounds."""
    groups = {
        variant: [writer(), *readers],
        "T4": [writer(), miss(50)],
        "T5": [writer(), miss(50)],
        "T6": [writer(), miss(50)],
        "T13": [writer("gap"), miss(900)],
    }
    args = [*controls(tmp_path), "--tool", *docs(tmp_path / "tool", groups)]
    got = verdict(tmp_path, args, capsys)
    row = got["tool"][0]
    assert (got["outcome"], got["rule"], row["missing"]) == ("reproduced", "R2", 388)
    assert (row["low"], row["high"]) == pytest.approx((1.1678e-4, 1.4286e-4), rel=1e-4)
    first = (tmp_path / "v" / "verdict.md").read_text().splitlines()[0]
    assert first == (
        "SYS: reproduced (R2). The independent tool found the name missing while "
        f"another process renamed over it, {variant} in 388 of 3,000,000 {syscall} "
        "lookups (1.29e-4 [1.17e-4, 1.43e-4])."
    )


def test_reproduced_names_each_variant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reason names every variant that missed, in the order given."""
    groups = {
        "T1": [writer(), miss(388)],
        "T10": [writer(), miss(5)],
        "T13": [writer("gap"), miss(900)],
    }
    args = [*controls(tmp_path), "--tool", *docs(tmp_path / "tool", groups)]
    assert verdict(tmp_path, args, capsys)["reason"] == (
        "The independent tool found the name missing while another process renamed "
        "over it, T1 in 388 of 3,000,000 stat lookups (1.29e-4 [1.17e-4, 1.43e-4]), "
        "T10 in 5 of 3,000,000 stat lookups (1.67e-6 [5.41e-7, 3.89e-6])"
    )


def test_checker_suspect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A PRISM cell that misses where the variant of its lookup did not, at the
    same rename rate and with the variant's bound below the cell's lower bound,
    makes PRISM's checker the suspect. A record without `holder` is a repeat of
    the cell at its default, the cell's rename rate pools its writers' rounds over
    their loops, 10,000 in 40 s, and verdict.md holds every table."""
    where = tmp_path / "out"
    old = {**STAT, "replaces": 200}
    new = {**old, "holder": "none", "writers_at": "first"}
    loops = [(4500, 15), (1000, 10), (4500, 15)]
    for second, (reads, loop) in enumerate(zip(SUSPECT, loops, strict=True)):
        record(where, second, new if second else old, [reads], loop=loop)
    tool = docs(tmp_path / "tool", clean())
    args = [*controls(tmp_path), "--tool", *tool, "--records", str(where)]
    got = verdict(tmp_path, args, capsys)
    assert got["system"] == "SYS"
    assert [(b["name"], b["mode"], b["missing"]) for b in got["bed"]] == [
        ("neg", "rename", 0),
        ("pos", "gap", 812),
    ]
    assert (got["outcome"], got["rule"], got["reason"]) == (
        "checker suspect",
        "R3",
        (
            "PRISM found the name missing where the independent tool did not, "
            f"{CELL} in 113 of 1,087,342 lookups (1.04e-4 [8.56e-5, 1.25e-4]) and T1 in "
            "none of 3,100,000 (< 9.66e-7)"
        ),
    )
    assert got["prism"] == [
        {
            "name": CELL,
            "lookup": "stat",
            "holder": "none",
            "placement": "cross_node",
            "repeats": 3,
            "lookups": 1_087_342,
            "missing": 113,
            "estale": 0,
            "torn": 0,
            "older": 0,
            "renames_per_s": pytest.approx(250.0),
            "low": pytest.approx(8.5648e-5, rel=1e-4),
            "high": pytest.approx(1.2494e-4, rel=1e-4),
        }
    ]
    counts = (
        "| lookups | missing | ESTALE | torn | older | missing (95%, independent) "
        "| renames/s |"
    )
    zero = "| 3,100,000 | 0 | 0 | 0 | 0 | < 9.66e-7 | 300 |"
    assert (tmp_path / "v" / "verdict.md").read_text().splitlines() == [
        f"SYS: checker suspect (R3). {got['reason']}.",
        "",
        f"| tool variant | syscall | writer {counts}",
        "|---" * 10 + "|",
        f"| T1 | stat | rename {zero}",
        f"| T2 | open | rename {zero}",
        f"| T3 | read | rename {zero}",
        f"| T7 | stat | rename {zero}",
        f"| T8 | stat | rename {zero}",
        f"| T9 | read | rename {zero}",
        (
            "| T13 | stat | gap | 3,000,000 | 900 | 0 | 0 | 0 | "
            "3.00e-4 [2.81e-4, 3.20e-4] | 300 |"
        ),
        "",
        f"| bed control | syscall | writer {counts}",
        "|---" * 10 + "|",
        "| neg | stat | rename | 3,000,000 | 0 | 0 | 0 | 0 | < 9.99e-7 | 300 |",
        (
            "| pos | stat | gap | 3,000,000 | 812 | 0 | 0 | 0 | "
            "2.71e-4 [2.52e-4, 2.90e-4] | 300 |"
        ),
        "",
        f"| PRISM cell | repeats {counts}",
        "|---" * 9 + "|",
        (
            f"| {CELL} | 3 | 1,087,342 | 113 | 0 | 0 | 0 | "
            "1.04e-4 [8.56e-5, 1.25e-4] | 250 |"
        ),
    ]


@pytest.mark.parametrize(
    ("placement", "lookup", "variant"),
    [
        ("cross_node", "stat", "T1"),
        ("cross_node", "open", "T2"),
        ("cross_node", "read", "T3"),
        ("same_node", "stat", "T8"),
        ("same_node", "read", "T9"),
    ],
)
def test_checker_clears_by_lookup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    placement: str,
    lookup: str,
    variant: str,
) -> None:
    """Each failing cell is cleared by the variant of its placement and lookup,
    which may rename exactly as often as the cell."""
    where = tmp_path / "out"
    params = {"lookup": lookup, "duration_s": 1.0, "placement": placement}
    for second, reads in enumerate(SUSPECT):
        record(where, second, params, [reads])
    tool = docs(tmp_path / "tool", clean())
    args = [*controls(tmp_path), "--tool", *tool, "--records", str(where)]
    assert verdict(tmp_path, args, capsys)["reason"] == (
        "PRISM found the name missing where the independent tool did not, "
        f"holder=none lookup={lookup} placement={placement} in 113 of 1,087,342 "
        f"lookups (1.04e-4 [8.56e-5, 1.25e-4]) and {variant} in none of 3,100,000 "
        "(< 9.66e-7)"
    )


def test_checker_names_each_cell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reason names every failing cell with the variant that cleared it."""
    where = tmp_path / "out"
    read = {"lookup": "read", "duration_s": 1.0, "placement": "same_node"}
    for second, reads in enumerate(SUSPECT):
        record(where, second, STAT, [reads])
        record(where, second + 3, read, [reads])
    tool = docs(tmp_path / "tool", clean())
    args = [*controls(tmp_path), "--tool", *tool, "--records", str(where)]
    assert verdict(tmp_path, args, capsys)["reason"] == (
        "PRISM found the name missing where the independent tool did not, "
        f"{CELL} in 113 of 1,087,342 lookups (1.04e-4 [8.56e-5, 1.25e-4]) and T1 in "
        "none of 3,100,000 (< 9.66e-7), holder=none lookup=read placement=same_node "
        "in 113 of 1,087,342 lookups (1.04e-4 [8.56e-5, 1.25e-4]) and T9 in none of "
        "3,100,000 (< 9.66e-7)"
    )


OPEN = {"lookup": "open", "duration_s": 1.0}


@pytest.mark.parametrize(
    ("t1", "repeats", "reason"),
    [
        (
            [writer(), reader(3_100_000)],
            [(STAT, (1_000_000, 2)), (STAT, (1_000_000, 2)), (STAT, (1_000_000, 1))],
            (
                f"PRISM cell {CELL}'s lower bound 5.41e-7 is not above T1's upper bound "
                "9.66e-7"
            ),
        ),
        (
            [writer(), reader(2_000_000)],
            [(STAT, reads) for reads in SUSPECT],
            "T1 has 2,000,000 lookups, below 3,000,000",
        ),
        (
            [writer(renames=6000), reader(3_100_000)],
            [(STAT, reads) for reads in SUSPECT],
            f"T1 renamed 200 times a second, below the 300 of PRISM cell {CELL}",
        ),
        (
            [writer(), reader(3_100_000)],
            [*((STAT, reads) for reads in SUSPECT), (OPEN, (400_000, 5))],
            "No variant matches PRISM cell holder=none lookup=open placement=same_node",
        ),
    ],
)
def test_checker_needs_every_condition(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    t1: list[dict[str, Any]],
    repeats: list[tuple[dict[str, Any], tuple[int, int]]],
    reason: str,
) -> None:
    """Without the variant of each failing cell's lookup at enough lookups, at the
    cell's rename rate or above, and with its bound below the cell's lower bound,
    the verdict is inconclusive. 5 misses in 3,000,000 lookups are a share above
    T1's bound but a lower bound below it, and same_node open, which fails after a
    cell that T1 clears, has no variant."""
    tool = docs(tmp_path / "tool", clean() | {"T1": t1})
    where = tmp_path / "out"
    for second, (params, reads) in enumerate(repeats):
        record(where, second, params, [reads])
    args = [*controls(tmp_path), "--tool", *tool, "--records", str(where)]
    got = verdict(tmp_path, args, capsys)
    assert (got["outcome"], got["rule"], got["reason"]) == (
        "inconclusive",
        "R4",
        reason,
    )


def test_not_reproduced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """No miss in 3,000,000 lookups of each variant and none in PRISM's cells
    without a holder is a verdict, whatever the ESTALE of any call, other errors,
    and a holder cell's misses. Each zero count gets its one-sided bound, and the
    cells are named by the params that differ between the records, given as files,
    with an unset param as null."""
    groups = clean(M) | {
        "T3": [
            writer(),
            reader(
                errors={"open ESTALE": 3, "read ESTALE": 12, "read EIO": 1},
                syscall="read",
            ),
        ],
        "T9": [writer(), {**reader(syscall="read"), "older": 5}],
    }
    where = tmp_path / "out"
    files = [
        record(where, 0, STAT, [(M, 0)]),
        record(
            where,
            1,
            {"lookup": "read", "placement": "cross_node", "replace_interval_ms": 1.0},
            [(M, 0)],
        ),
        record(
            where,
            2,
            {**STAT, "holder": "writer_node"},
            [(M, 9)],
            {"estale": 4, "torn": 2, "older": 1},
        ),
    ]
    args = ["--tool", *docs(tmp_path / "tool", groups), "--records", *map(str, files)]
    got = verdict(tmp_path, [*controls(tmp_path), *args], capsys)
    assert (got["outcome"], got["rule"], got["reason"]) == (
        "not reproduced",
        "R3n",
        "Neither the independent tool nor PRISM found the name missing",
    )
    t1, t3, t9 = got["tool"][0], got["tool"][2], got["tool"][5]
    assert (t1["low"], t1["high"]) == (0.0, pytest.approx(9.98577e-07, rel=1e-5))
    assert (t3["name"], t3["missing"], t3["estale"]) == ("T3", 0, 15)
    assert (t9["name"], t9["older"]) == ("T9", 5)
    held = got["prism"][2]
    assert [held[k] for k in ("missing", "estale", "torn", "older")] == [9, 4, 2, 1]
    assert [c["name"] for c in got["prism"]] == [
        (
            "duration_s=1.0 holder=none lookup=stat placement=cross_node "
            "replace_interval_ms=0.0"
        ),
        (
            "duration_s=null holder=none lookup=read placement=cross_node "
            "replace_interval_ms=1.0"
        ),
        (
            "duration_s=1.0 holder=writer_node lookup=stat placement=cross_node "
            "replace_interval_ms=0.0"
        ),
    ]


def test_cells_split_by_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Records of the same params and two scenario versions are two cells, each
    named by its version."""
    where = tmp_path / "out"
    record(where, 0, STAT, [(M, 0)], version=5)
    record(where, 1, STAT, [(M, 0)], version=6)
    args = ["--tool", *docs(tmp_path / "tool", clean(M)), "--records", str(where)]
    got = verdict(tmp_path, [*controls(tmp_path), *args], capsys)
    assert [c["name"] for c in got["prism"]] == [
        f"{CELL} scenario_version=5",
        f"{CELL} scenario_version=6",
    ]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        *(
            (
                {name: [writer(), reader(M - 1, syscall=syscall)]},
                f"{name} has 2,999,999 lookups, below 3,000,000",
            )
            for name, syscall in (
                ("T1", "stat"),
                ("T2", "open"),
                ("T3", "read"),
                ("T7", "stat"),
                ("T8", "stat"),
                ("T9", "read"),
            )
        ),
        ({"T7": []}, "T7 has 0 lookups, below 3,000,000"),
        (
            {"T8": [writer(), reader(torn=3)]},
            "T8 saw a torn file in 3 of 3,000,000 lookups",
        ),
    ],
)
def test_not_reproduced_needs_every_variant(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, list[dict[str, Any]]],
    reason: str,
) -> None:
    """With no failing PRISM cell, a variant short of 3,000,000 lookups, missing,
    or with a torn file leaves the verdict inconclusive, never checker suspect."""
    groups = clean(M) | change
    args = [*controls(tmp_path), "--tool", *docs(tmp_path / "tool", groups)]
    got = verdict(tmp_path, args, capsys)
    assert (got["outcome"], got["rule"], got["reason"]) == (
        "inconclusive",
        "R4",
        reason,
    )


NEED = "The controls need a bed negative, a bed positive, and T13"


@pytest.mark.parametrize(
    ("bed", "t13", "reason"),
    [
        (
            {"neg2": [writer(), miss(1)]},
            [writer("gap"), miss(900)],
            (
                "Bed negative control neg2 made 3,000,000 lookups and missed the name "
                "in 1, where it must make 3,000,000 or more and miss in none"
            ),
        ),
        (
            {"neg2": [writer(), reader(M - 1)]},
            [writer("gap"), miss(900)],
            (
                "Bed negative control neg2 made 2,999,999 lookups and missed the name "
                "in 0, where it must make 3,000,000 or more and miss in none"
            ),
        ),
        (
            {"pos2": [writer("gap"), reader()]},
            [writer("gap"), miss(900)],
            "Positive control pos2 never missed the name",
        ),
        ({}, [writer("gap"), reader()], "Positive control T13 never missed the name"),
        ({"neg": []}, [writer("gap"), miss(900)], NEED),
        ({"pos": []}, [writer("gap"), miss(900)], NEED),
        ({}, [], NEED),
    ],
)
def test_controls(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bed: dict[str, list[dict[str, Any]]],
    t13: list[dict[str, Any]],
    reason: str,
) -> None:
    """A negative control that missed or ran short, a positive control that never
    missed, each after one that held, or a control not given stops the verdict at
    R1, before T1's misses."""
    groups = {"neg": [writer(), reader()], "pos": [writer("gap"), miss(812)]} | bed
    groups = {name: group for name, group in groups.items() if group}
    tool = {"T1": [writer(), miss(388)], "T13": t13}
    args = ["--bed-tool", *docs(tmp_path / "bed", groups)]
    args += ["--tool", *docs(tmp_path / "tool", {k: v for k, v in tool.items() if v})]
    got = verdict(tmp_path, args, capsys)
    assert (got["outcome"], got["rule"], got["reason"]) == (
        "inconclusive",
        "R1",
        reason,
    )


def test_prints_first_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Without --json the script prints verdict.md's first line."""
    out = tmp_path / "v"
    first = f"BED_XFS: inconclusive (R1). {NEED}."
    assert rename_verdict.main(["--system", "BED_XFS", "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"{first}\n"
    assert (out / "verdict.md").read_text().splitlines()[0] == first


def write(path: Path, text: str) -> str:
    path.write_text(text)
    return str(path)


def test_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Each input that is not what its flag reads exits 2 with a usage error that
    names the file, on stdout as JSON with --json, and always on stderr."""
    other = make_record(make_phase([(0, 10**9, 0, 10)]), scenario="coord.lock")
    run = record(tmp_path / "out", 0, STAT, [(M, 0)])
    lost = tmp_path / "lost"
    lost.mkdir()
    write(lost / run.name, run.read_text())
    raw = lost / f"{run.stem}-coord" / "r0-replace.json"
    tree = record(tmp_path / "tree", 0, {"unit": "tree", "duration_s": 1.0}, [(M, 0)])
    newer = record(tmp_path / "newer", 0, {**STAT, "spin": 1}, [(M, 0)])
    idle = record(tmp_path / "idle", 0, STAT, [(0, 0)])
    cases = [
        (
            ["--tool", write(tmp_path / "a.json", "{}")],
            f"{tmp_path}/a.json is not a rename_race document",
        ),
        (
            ["--tool", write(tmp_path / "b.json", "[]")],
            f"{tmp_path}/b.json is not a rename_race document",
        ),
        (
            [
                "--bed-tool",
                write(tmp_path / "c.json", json.dumps({**reader(), "format": 2})),
            ],
            f"{tmp_path}/c.json has rename_race format 2; this script reads format 1",
        ),
        (
            ["--tool", write(tmp_path / "d.json", "{")],
            (
                f"cannot read {tmp_path}/d.json: Expecting property name enclosed in "
                "double quotes: line 1 column 2 (char 1)"
            ),
        ),
        (
            [
                "--tool",
                write(
                    tmp_path / "g.json",
                    json.dumps({"tool": "rename_race", "format": 1, "role": "writer"}),
                ),
            ],
            f"{tmp_path}/g.json lacks mode, renames, elapsed_ns",
        ),
        (
            [
                "--tool",
                write(
                    tmp_path / "i.json",
                    json.dumps({"tool": "rename_race", "role": "writer"}),
                ),
            ],
            f"{tmp_path}/i.json is not a rename_race document",
        ),
        (
            [
                "--tool",
                write(
                    tmp_path / "h.json",
                    json.dumps({"tool": "rename_race", "format": 1}),
                ),
            ],
            f"{tmp_path}/h.json lacks role",
        ),
        (
            ["--tool", *docs(tmp_path / "w", {"T1": [writer(), writer(), reader()]})],
            "T1 needs one writer document and readers of one syscall",
        ),
        (
            [
                "--tool",
                *docs(
                    tmp_path / "s", {"T1": [writer(), reader(), reader(syscall="open")]}
                ),
            ],
            "T1 needs one writer document and readers of one syscall",
        ),
        (
            ["--tool", *docs(tmp_path / "z", {"T1": [writer(), reader(0)]})],
            "T1 made no lookup",
        ),
        (
            ["--tool", *docs(tmp_path / "m", {"T1": [writer("gap"), reader()]})],
            "T1 needs a rename writer, not gap",
        ),
        (
            ["--tool", *docs(tmp_path / "n", {"T13": [writer(), miss(5)]})],
            "T13 needs a gap writer, not rename",
        ),
        (
            ["--records", write(tmp_path / "e.json", "{}")],
            f"{tmp_path}/e.json is not a coord.replace record",
        ),
        (
            ["--records", write(tmp_path / "f.json", other.model_dump_json())],
            f"{tmp_path}/f.json is not a coord.replace record",
        ),
        (
            ["--records", str(tree)],
            (
                f"{tree} is a coord.replace record of unit=tree; the verdict reads "
                "unit=file records"
            ),
        ),
        (
            ["--records", str(newer)],
            (f"{newer} has invalid params: spin: Extra inputs are not permitted"),
        ),
        (
            ["--records", str(idle)],
            f"PRISM cell {CELL} made no lookup",
        ),
        (
            ["--records", str(lost)],
            f"cannot read {raw}: [Errno 2] No such file or directory: '{raw}'",
        ),
        ([], "the following arguments are required: --system"),
    ]
    for args, message in cases:
        system = ["--system", "SYS"] if args else []
        argv = [*system, "--out", str(tmp_path / "v"), *args, "--json"]
        assert rename_verdict.main(argv) == 2, message
        got = capsys.readouterr()
        assert json.loads(got.out) == {"error": {"kind": "usage", "message": message}}
        assert got.err == f"rename_verdict: {message}\n"
    assert rename_verdict.main(["--out", str(tmp_path / "v")]) == 2
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "v").exists()


@pytest.mark.parametrize(
    ("role", "field"),
    [("writer", k) for k in ("mode", "renames", "elapsed_ns")]
    + [("reader", k) for k in ("syscall", "lookups", "torn", "older", "errors")],
)
def test_tool_document_lacks_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], role: str, field: str
) -> None:
    """A tool document without a field that the script reads for its role exits 2
    with a usage error naming the file and the field."""
    doc = writer() if role == "writer" else reader()
    del doc[field]
    path = write(tmp_path / "T1-0.json", json.dumps(doc))
    argv = ["--system", "SYS", "--out", str(tmp_path / "v"), "--tool", path]
    assert rename_verdict.main(argv) == 2
    assert capsys.readouterr().err == f"rename_verdict: {path} lacks {field}\n"


@pytest.mark.parametrize(
    ("rank", "field"), [(0, "rounds"), (0, "loop_ns"), (1, "reads"), (1, "kinds")]
)
def test_raw_doc_lacks_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rank: int, field: str
) -> None:
    """A raw doc of a writer, rank 0, or a reader, rank 1, without a field that the
    script reads for its role exits 2 with a usage error naming the raw doc and
    the field."""
    run = record(tmp_path / "out", 0, STAT, [(M, 0)])
    raw = run.parent / f"{run.stem}-coord" / f"r{rank}-replace.json"
    doc = json.loads(raw.read_text())
    del doc[field]
    raw.write_text(json.dumps(doc))
    argv = ["--system", "SYS", "--out", str(tmp_path / "v"), "--records", str(run)]
    assert rename_verdict.main(argv) == 2
    assert capsys.readouterr().err == f"rename_verdict: {raw} lacks {field}\n"
