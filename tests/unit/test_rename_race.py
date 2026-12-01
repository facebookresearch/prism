# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The rename race counts of coord.replace: the summary's `replace_*` fields,
pooled over the reader docs of a cell's repeats or of a failed run, the text
report's `rename race` table, the answer lines, and the graphs page's numbers
table note."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_caption_outcomes import lead_table
from test_graphs_page import drawn, graphs_view

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo, RunRecord, SideFile
from prism_bench.summary import build_summary

STAT = {"lookup": "stat", "duration_s": 1, "replaces": 1000000}
WRITER = {"role": "writer", "rounds": 9, "loop_ns": 10**9, "owned": 1}
PATH = "/mnt/s/prism-r/f0"
NFS = "nfs4:/mnt/fixture"
FAILED = "coord.replace-20261001T120900Z-00000000"
FIRST = (
    f"reader 1 {PATH}: stat of {PATH} raised ENOENT on read 1841 (inode 1180 -> 1183)"
)
NONE_MISSED = (
    "0 of 739,516 lookups found the name missing, < 4.05e-6 at 95% if lookups are "
    "independent, 13 got a stale file handle"
)
SOME_MISSED = (
    "113 of 1,087,342 lookups found the name missing, 1.04e-4 [8.56e-5, 1.25e-4] at "
    "95% if lookups are independent"
)

Doc = dict[str, Any] | None


def reader(
    reads: int,
    missing: int = 0,
    estale: int = 0,
    torn: int = 0,
    older: int = 0,
    witness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A reader's raw doc of `reads` lookups with the counts of each kind and,
    when given, `witness` as its first missing witness."""
    kinds = {"missing": missing, "estale": estale, "torn": torn, "older": older}
    witnesses = {} if witness is None else {"missing": witness}
    return {"role": "reader", "reads": reads, "kinds": kinds, "witnesses": witnesses}


def witness(read: int, **sides: int | None) -> dict[str, Any]:
    """A missing witness on read `read` of reader 1, with `sides` over its
    versions and inodes, each None by default."""
    found = dict.fromkeys(("version", "ino"), None)
    return {
        "text": f"reader 1 {PATH}: stat of {PATH} raised ENOENT on read {read}",
        **{f"{k}_{side}": found[k] for k in found for side in ("before", "after")},
        **sides,
    }


def run(
    minute: int, params: dict[str, Any] | None = None, failed: bool = False
) -> RunRecord:
    """A coord.replace record of 3 ranks on one node of an nfs4 target, started
    `minute` minutes after T0, that `failed` with a promised violation."""
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, rank=0, message="violated")
    return make_record(
        make_phase([(0, 10**9, 0, 100)] * 3, name="replace"),
        scenario="coord.replace",
        params=STAT if params is None else params,
        started_at=T0 + timedelta(minutes=minute),
        fs_type="nfs4",
        status="failed" if failed else "ok",
        error=error if failed else None,
    )


def fields(row: Any) -> tuple[Any, ...]:
    """The `replace_*` fields of a cell or failed phase row."""
    return (
        row.replace_lookups,
        row.replace_missing,
        row.replace_estale,
        row.replace_torn,
        row.replace_older,
        row.replace_first_missing,
    )


def summarize(*runs: tuple[RunRecord, list[Doc]]) -> Any:
    """The summary of each record with its ranks' raw docs, None for a rank
    without a readable file."""
    raws = {r.run_id: {"replace": docs} for r, docs in runs}
    return build_summary([r for r, _ in runs], raws=raws)


def test_cells_pool_the_reader_docs_of_every_repeat() -> None:
    """A cell sums the lookups and each kind of its readers' docs over its
    repeats, leaves out the writer's doc, which has no `kinds`, and words the
    first missing witness in repeat and then rank order with the versions its
    reader read around it."""
    first = witness(41, version_before=41, version_after=42)
    later = reader(180_000, 21, witness=witness(9))
    summary = summarize(
        (run(0), [WRITER, reader(180_000, 37, 1, 2, 3, first), later]),
        (
            run(1),
            [WRITER, reader(183_671, 55, 12, witness=witness(7)), reader(183_671)],
        ),
        (run(2), [WRITER, reader(180_000), reader(180_000)]),
    )
    (cell,) = summary.cells
    text = f"reader 1 {PATH}: stat of {PATH} raised ENOENT on read 41"
    assert fields(cell) == (
        1_087_342,
        113,
        13,
        2,
        3,
        f"{text} (version 41 -> 42)",
    )
    assert cell.caveats == []


@pytest.mark.parametrize(
    ("sides", "words"),
    [
        ({"ino_before": 77, "ino_after": None}, " (inode 77 -> -)"),
        ({"version_before": None, "version_after": 5}, " (version - -> 5)"),
        ({}, ""),
    ],
)
def test_first_missing_names_the_sides_it_has(
    sides: dict[str, int | None], words: str
) -> None:
    """A witness of a stat or open lookup gives the inodes around it, one of a
    read the versions, `-` for a side with none, and a witness with neither
    side gives its text alone."""
    found = reader(9, 1, witness=witness(3, **sides))
    summary = summarize((run(0), [WRITER, found, reader(9)]))
    text = f"reader 1 {PATH}: stat of {PATH} raised ENOENT on read 3"
    assert summary.cells[0].replace_first_missing == text + words


@pytest.mark.parametrize(
    ("docs", "caveat"),
    [
        pytest.param([WRITER, reader(10), None], "missing raw rank 2", id="rank"),
        pytest.param([None] * 3, "no raw side file", id="file"),
        pytest.param([WRITER, None, None], "missing raw ranks 1, 2", id="ranks"),
    ],
)
def test_cells_need_every_reader_doc(docs: list[Doc], caveat: str) -> None:
    """A repeat without a reader's doc, which may hold the misses, leaves every
    count of the cell empty and gives its phase the caveat that says why, while
    the other repeat's docs are whole."""
    summary = summarize(
        (run(0), [WRITER, reader(10), reader(10)]),
        (run(1), docs),
    )
    (cell,) = summary.cells
    assert (fields(cell), cell.caveats) == ((None,) * 6, [caveat])


def test_cells_of_writers_at_last_need_the_low_ranks_docs() -> None:
    """Under `writers_at=last` the top rank writes, so its absent doc leaves the
    counts whole, and the two low ranks are the readers."""
    params = {**STAT, "writers_at": "last"}
    summary = summarize((run(0, params), [reader(4, 1), reader(5), None]))
    (cell,) = summary.cells
    assert (fields(cell), cell.caveats) == ((9, 1, 0, 0, 0, None), [])


@pytest.mark.parametrize(
    "doc",
    [
        pytest.param({"reads": 10, "estale": 0, "faults": {}}, id="no-role"),
        pytest.param({"role": "reader", "reads": 10, "estale": 0}, id="tree"),
    ],
)
def test_cells_need_kinds(doc: dict[str, Any]) -> None:
    """A reader's doc without `kinds`, as under `unit=tree` or from a build
    whose docs had no `role`, gives no counts."""
    summary = summarize((run(0), [None, doc, doc]))
    assert fields(summary.cells[0]) == (None,) * 6


def test_failed_phase_keeps_its_counts() -> None:
    """A run that failed on a promised violation has no cell, and its failed
    phase row keeps the counts of its readers' docs."""
    summary = summarize((run(0, failed=True), [WRITER, reader(9, 4), reader(9)]))
    assert summary.cells == []
    (row,) = summary.failed_phases
    assert fields(row) == (18, 4, 0, 0, 0, None)


def write(root: Path, r: RunRecord, docs: Sequence[Doc]) -> None:
    """Write `r` under `root` with each doc of `docs` as its rank's raw file."""
    sides = []
    for rank, doc in enumerate(docs):
        if doc is None:
            continue
        path = f"{r.run_id}-coord/r{rank}-replace.json"
        body = json.dumps(doc)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(body)
        sha = hashlib.sha256(body.encode()).hexdigest()
        sides.append(SideFile(path=path, kind="raw", sha256=sha))
    r = r.model_copy(update={"side_files": sides})
    (root / f"{r.run_id}.json").write_text(r.model_dump_json())


@pytest.fixture
def records(tmp_path: Path) -> Path:
    """A dir of four coord.replace cells and a failed run: stat lookups with
    misses over 3 repeats, read lookups with none and 13 ESTALE, open lookups
    of no lookup at all, and a failed run of the read cell."""
    read = {**STAT, "lookup": "read"}
    open_ = {**STAT, "lookup": "open"}
    first = witness(1841, ino_before=1180, ino_after=1183)
    for minute, (params, docs) in enumerate(
        [
            (STAT, [WRITER, reader(180_000, 37, witness=first), reader(180_000)]),
            (STAT, [WRITER, reader(183_671, 39), reader(183_671)]),
            (STAT, [WRITER, reader(180_000, 37), reader(180_000)]),
            (read, [WRITER, reader(369_761, estale=8), reader(369_755, estale=5)]),
            (open_, [WRITER, reader(0), reader(0)]),
        ]
    ):
        write(tmp_path, run(minute, params), docs)
    write(tmp_path, run(9, read, failed=True), [WRITER, reader(70, 7), reader(30)])
    return tmp_path


def test_text_report_states_the_rename_race(
    records: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The answers give, after the scaling clause, a line per cell with a lookup,
    none for the cell of no lookup, the failed repeats' line with the race
    counts of their phase, and the kept verify mismatch of their cell, and the
    `rename race` table a row per cell and failed
    run, sorted by cell, with the share's exact interval, its upper bound when
    none missed, and `-` without a lookup."""
    assert main(["report", str(records)]) == 0
    out = capsys.readouterr().out.splitlines()
    failed = (
        "  coord.replace: 1 of 2 repeats failed (verify_mismatch) at 3r·1n with "
        "lookup=read: violated; replace: 7 of 100 lookups found the name missing, "
        "7.00e-2 [2.86e-2, 1.39e-1] at 95% if lookups are independent"
    )
    lines = [
        f"  coord.replace lookup=read ranks=3 on {NFS}: {NONE_MISSED}",
        f"  coord.replace lookup=stat ranks=3 on {NFS}: {SOME_MISSED}",
        failed,
        (
            f"  coord.replace lookup=read ranks=3 on {NFS}: kept verify mismatch, which "
            "no later attempt that passes undoes"
        ),
    ]
    assert [line for line in out if line.startswith("  coord.replace")][1:] == lines
    start = out.index("rename race")
    table = out[start + 1 : out.index("", start)]
    assert [re.split(r"  +", line) for line in table] == [
        ["target", "cell", "repeats", "lookups", "missing", "estale", "torn"]
        + ["older", "missing (95%, independent)", "first missing"],
        [NFS, "lookup=open ranks=3", "1", "0", "0", "0", "0", "0", "-", "-"],
        [NFS, "lookup=read ranks=3", "1", "739,516", "0", "13", "0", "0"]
        + ["< 4.05e-6", "-"],
        [NFS, f"lookup=read ranks=3 from failed run {FAILED}", "1", "100", "7"]
        + ["0", "0", "0", "7.00e-2 [2.86e-2, 1.39e-1]", "-"],
        [NFS, "lookup=stat ranks=3", "3", "1,087,342", "113", "0", "0", "0"]
        + ["1.04e-4 [8.56e-5, 1.25e-4]", FIRST],
    ]


def test_rename_race_doc_names_each_column(
    records: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """docs/dashboards.md, which describes the text report's `rename race` table,
    names each column the table prints after the target and the cell."""
    assert main(["report", str(records)]) == 0
    out = capsys.readouterr().out.splitlines()
    header = re.split(r"  +", out[out.index("rename race") + 1])
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    start = doc.index("a section headed `rename race` follows")
    section = doc[start : doc.index("\n", start)]
    assert [name for name in header[2:] if f"`{name}`" not in section] == []


@needs_node
def test_numbers_table_states_the_rename_race(records: Path, tmp_path: Path) -> None:
    """The graphs page's numbers table gives each coord.replace cell with a
    lookup a note labeled `rename race`, with the counts from its answer line
    at the selected lookup method."""
    out = tmp_path / "out"
    assert main(["report", str(records), "--out", str(out)]) == 0
    (b,) = [b for b in graphs_view(out)["benchmarks"] if b["name"] == "coord.replace"]
    assert [
        (n["params"]["lookup"], n["outcomes"]) for n in b["parts"][0]["numbers"]
    ] == [
        ("open", {}),
        ("read", {"rename race": NONE_MISSED}),
        ("stat", {"rename race": SOME_MISSED}),
    ]
    for lookup, note in [
        ("open", ""),
        ("read", f"rename race: {NONE_MISSED}"),
        ("stat", f"rename race: {SOME_MISSED}"),
    ]:
        query = "?view=bench&b=coord.replace"
        if lookup != "open":
            query += f"&pin:coord.replace:replace:lookup={lookup}"
        nodes, _ = drawn(out, query)
        assert [(r["lookup"], r["note"]) for r in lead_table(nodes)] == [(lookup, note)]


def test_text_report_without_counts_has_no_race_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A coord.replace record without raw side files has no counts, so the text
    report has no `rename race` section."""
    write(tmp_path, run(0), [None] * 3)
    assert main(["report", str(tmp_path)]) == 0
    assert "rename race" not in capsys.readouterr().out.splitlines()
