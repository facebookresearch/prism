# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism report --xcheck`: the `xchecks` rows of cross-check documents, the
compare rows that cover a cell, the `cross-check out of band` finding, the text
report's table, the JSON and CSV outputs, the flag's errors, and the evidence
page's section."""

import csv
import json
import re
from pathlib import Path
from typing import Any

import pytest
from support.records import make_phase, make_record

from prism_bench.cli import main
from prism_bench.crosscheck import (
    Count,
    OutcomeResult,
    RatioResult,
    XcheckDocument,
    binomial_bounds,
)
from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck
from prism_bench.report import render_xchecks
from prism_bench.summary import build_summary, xcheck_rows_for

TESTS = Path(__file__).resolve().parents[1]
FIXTURE = TESTS / "fixtures" / "xcheck" / "sqlite-xfs.json"
RATE = str(TESTS / "fixtures" / "records" / "rate-10gbps.json")
SECOND = 10**9


def document(**fields: Any) -> XcheckDocument:
    """The fixture's compare document of `swarm.sqlite` on xfs, which passed, with
    `fields` replacing its own."""
    return XcheckDocument.model_validate({**json.loads(FIXTURE.read_text()), **fields})


CONTROL = RatioResult(median_ratio=21.4, interval=(19.8, 23.1), band=(0.9, 1.1))
FLOOR = "reference median 1.8 us is below the 20 us floor"
NOT_FOUND = "sqlite3 not found in --tools-dir or on PATH"


def documents() -> dict[str, XcheckDocument]:
    """Seven documents of one case, given out of order: a compare document of each
    verdict on its own filesystem, a control that ended as expected, and an A/A
    run that did not."""
    return {
        "control.json": document(mode="control", verdict="out_of_band", result=CONTROL),
        "floor.json": document(fs_type="nfs", verdict="below_floor", reason=FLOOR),
        "aa.json": document(fs_type="ext4", mode="aa", verdict="inconclusive"),
        "pass.json": document(),
        "band.json": document(fs_type="btrfs", verdict="out_of_band", result=CONTROL),
        "spread.json": document(fs_type="ext4", verdict="inconclusive"),
        "missing.json": document(
            fs_type="tmpfs",
            verdict="not_run",
            reason=NOT_FOUND,
            result=None,
            tool={"name": "sqlite3", "license": "public domain", "error": "not found"},
        ),
    }


def test_xchecks_rows() -> None:
    """Each document is one row, sorted by case, filesystem, mode, and row, with a
    ratio document's numbers, an outcome document's counts and bounds, and an
    unjudged outcome document's counts alone."""
    outcome = OutcomeResult(
        prism=Count(40000, 80000),
        reference=Count(39800, 80000),
        prism_bounds=binomial_bounds(40000, 80000),
        reference_bounds=binomial_bounds(39800, 80000),
    )
    unjudged = outcome.model_copy(
        update={"prism_bounds": None, "reference_bounds": None}
    )
    given = {
        "b8/xfs.json": document(),
        "b8/nfs.json": document(
            case="coord.append/cross-node", fs_type="nfs", row="lost", result=outcome
        ),
        "b8/few.json": document(
            case="coord.append/cross-node",
            fs_type="ext4",
            row="lost",
            verdict="inconclusive",
            result=unjudged,
        ),
    }
    rows = build_summary([], xchecks=given).xchecks
    assert [(r.case, r.fs_type, r.file) for r in rows] == [
        ("coord.append/cross-node", "ext4", "b8/few.json"),
        ("coord.append/cross-node", "nfs", "b8/nfs.json"),
        ("swarm.sqlite/private-wal", "xfs", "b8/xfs.json"),
    ]
    few, nfs, xfs = (r.model_dump() for r in rows)
    assert {k: xfs[k] for k in ("reference", "origin", "median_ratio", "band_hi")} == {
        "reference": "sqlite3 3.34.1",
        "origin": "host",
        "median_ratio": 0.972636815920398,
        "band_hi": 1.1,
    }
    assert (round(xfs["interval_lo"], 6), round(xfs["interval_hi"], 6)) == (
        0.959596,
        0.985366,
    )
    assert xfs["prism_k"] is None
    counts = ("prism_k", "prism_n", "tool_k", "tool_n")
    assert [nfs[k] for k in counts] == [40000, 80000, 39800, 80000]
    bounds = ("prism_lo", "prism_hi", "tool_lo", "tool_hi")
    assert [round(nfs[k], 6) for k in bounds] == [
        0.496529,
        0.503471,
        0.494029,
        0.500971,
    ]
    assert (nfs["median_ratio"], few["prism_k"], few["prism_lo"]) == (None, 40000, None)


CELL = {"share": "private", "journal": "wal"}


@pytest.mark.parametrize(
    ("fields", "cell", "found"),
    [
        ({}, {}, True),
        ({"fs_type": "ext4"}, {}, False),
        ({"source_digest": "77aa01be9c3d"}, {}, False),
        ({"source_digest": "77aa01be9c3d"}, {"source_digest": None}, False),
        ({"source_digest": None}, {}, False),
        ({"source_digest": None}, {"source_digest": None}, False),
        ({"mode": "aa"}, {}, False),
        ({"params": {"journal": "delete"}}, {}, False),
        ({"params": {"share": "private"}}, {}, False),
        ({"scenario_version": 2}, {}, False),
        ({"scenario": "swarm.state"}, {}, False),
        ({"world_size": 8, "num_nodes": 4}, {}, False),
        ({"world_size": 2}, {}, False),
        ({"num_nodes": 2}, {}, False),
        ({"world_size": None, "num_nodes": None}, {}, False),
        ({"world_size": 8, "num_nodes": 4}, {"world_size": 8, "num_nodes": 4}, True),
    ],
    ids=[
        "match",
        "other-fs",
        "other-build",
        "cell-build-unknown",
        "row-build-unknown",
        "both-builds-unknown",
        "aa",
        "other-param",
        "fewer-params",
        "other-version",
        "other-scenario",
        "other-world",
        "other-ranks",
        "other-nodes",
        "world-unknown",
        "same-world",
    ],
)
def test_xcheck_rows_for(
    fields: dict[str, Any], cell: dict[str, Any], found: bool
) -> None:
    """A compare row covers a cell of its scenario, version, ranks, nodes, and
    filesystem whose params equal the row's, every one, from one known build."""
    (row,) = build_summary([], xchecks={"x.json": document(**fields)}).xchecks
    key: dict[str, Any] = {
        "world_size": 1,
        "num_nodes": 1,
        "fs_type": "xfs",
        "source_digest": "3f1c9a20b7d4",
        **cell,
    }
    rows = xcheck_rows_for("swarm.sqlite", 3, CELL, rows=[row], **key)
    assert rows == ([row] if found else [])


def test_document_without_world_covers_nothing() -> None:
    """A document written before the kit recorded its ranks and nodes still
    loads, and its compare row covers no cell."""
    fields = json.loads(FIXTURE.read_text())
    del fields["world_size"], fields["num_nodes"]
    (row,) = build_summary(
        [], xchecks={"old.json": XcheckDocument.model_validate(fields)}
    ).xchecks
    assert (row.world_size, row.num_nodes) == (None, None)
    key = ("swarm.sqlite", 3, CELL, 1, 1, "xfs", "3f1c9a20b7d4")
    assert xcheck_rows_for(*key, [row]) == []


def test_out_of_band_finding() -> None:
    """Only a compare document that ended out of band is a finding: a control is
    meant to, and an A/A run says nothing about PRISM."""
    findings = build_summary([], xchecks=documents()).findings
    assert [f.model_dump(exclude={"consequence"}) for f in findings] == [
        {
            "severity": "warning",
            "kind": "cross-check out of band",
            "target": None,
            "count": 1,
            "title": "1 cross-check disagreed with PRISM",
            "detail": (
                "swarm.sqlite/private-wal on btrfs: PRISM/sqlite3 21.400, interval "
                "19.800 to 23.100, band 0.9 to 1.1 (provisional)"
            ),
            "scopes": ["swarm.sqlite/private-wal on btrfs: commit"],
        }
    ]


def test_render_xchecks_literal() -> None:
    """One line per document, a control's and an A/A run's result followed by
    whether it ended as expected, and nothing without documents."""
    case = "swarm.sqlite/private-wal"
    ratio = "PRISM/sqlite3 0.973"
    band = f"{ratio}, interval 0.960 to 0.985, band 0.9 to 1.1 (provisional)"
    far = "21.400, interval 19.800 to 23.100, band 0.9 to 1.1 (provisional)"
    head = "case                      fs     mode     reference        verdict       "
    assert render_xchecks(build_summary([], xchecks=documents())) == "\n".join(
        [
            "independent cross-checks",
            f"{head}result",
            f"{case}  btrfs  compare  sqlite3 3.34.1   out_of_band   PRISM/sqlite3 {far}",
            (
                f"{case}  ext4   aa       sqlite3 3.34.1   inconclusive  sqlite3/sqlite3 "
                "0.973, interval 0.960 to 0.985, band 0.9 to 1.1 (provisional) "
                "(A/A: FAILED)"
            ),
            f"{case}  ext4   compare  sqlite3 3.34.1   inconclusive  {band}",
            f"{case}  nfs    compare  sqlite3 3.34.1   below_floor   {ratio}, but the "
            + FLOOR,
            f"{case}  tmpfs  compare  sqlite3 unknown  not_run       {NOT_FOUND}",
            f"{case}  xfs    compare  sqlite3 3.34.1   pass          {band}",
            f"{case}  xfs    control  sqlite3 3.34.1   out_of_band   PRISM/sqlite3 {far} "
            + "(control: expected)",
            "",
            "",
        ]
    )
    assert render_xchecks(build_summary([])) == ""


def report(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any]:
    code = main(["report", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_report_xcheck_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The text report shows the document after the answers, `--json` carries its
    row, and `--out` writes it to csv/xchecks.csv."""
    assert main(["report", RATE, "--xcheck", str(FIXTURE)]) == 0
    text = capsys.readouterr().out
    block = (
        "\nindependent cross-checks\n"
        "case                      fs   mode     reference       verdict  result\n"
        "swarm.sqlite/private-wal  xfs  compare  sqlite3 3.34.1  pass     PRISM/sqlite3 "
        "0.973, interval 0.960 to 0.985, band 0.9 to 1.1 (provisional)\n\n"
    )
    assert text.index("answers for run") < text.index(block) < text.index("job_id")
    code, doc = report(capsys, RATE, "--xcheck", str(FIXTURE), "--out", str(tmp_path))
    assert code == 0
    assert [(x["case"], x["file"]) for x in doc["xchecks"]] == [
        ("swarm.sqlite/private-wal", str(FIXTURE))
    ]
    assert "csv/xchecks.csv" in doc["written"]
    with (tmp_path / "csv" / "xchecks.csv").open() as f:
        header, row = list(csv.reader(f))
    assert header == [
        "case",
        "scenario",
        "scenario_version",
        "fs_type",
        "mode",
        "row",
        "statistic",
        "reference",
        "license",
        "origin",
        "sha256",
        "verdict",
        "result",
        "median_ratio",
        "interval_lo",
        "interval_hi",
        "band_lo",
        "band_hi",
        "prism_k",
        "prism_n",
        "tool_k",
        "tool_n",
        "prism_lo",
        "prism_hi",
        "tool_lo",
        "tool_hi",
        "source_digest",
        "params",
        "world_size",
        "num_nodes",
        "file",
    ]
    assert dict(zip(header, row))["params"] == '{"journal":"wal","share":"private"}'


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        pytest.param(None, "is not UTF-8", id="not-utf8"),
        pytest.param(
            b"nope",
            "is not valid JSON: Expecting value: line 1 column 1 (char 0)",
            id="not-json",
        ),
        pytest.param(
            b'{"case": "a", "case": "b"}',
            "is not valid JSON: found key 'case' twice",
            id="key-twice",
        ),
        pytest.param(
            b"[" * 100_000 + b"]" * 100_000,
            "is not valid JSON: nested too deep",
            id="nested-too-deep",
        ),
    ],
)
def test_report_refuses_a_cross_check_file_that_does_not_parse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad: bytes | None,
    message: str,
) -> None:
    """A cross-check file with a non-UTF-8 byte or invalid JSON, including a key
    named twice or nesting deeper than the JSON parser can go, fails validation
    and names the file."""
    path = tmp_path / "cross-check.json"
    good = FIXTURE.read_bytes().replace(b"mean time", b"caf\xc3\xa9 time", 1)
    path.write_bytes(good)
    code, doc = report(capsys, RATE, "--xcheck", str(path))
    assert (code, [x["statistic"] for x in doc["xchecks"]]) == (
        0,
        ["café time of one committed transaction"],
    )
    path.write_bytes(good.replace(b"\xc3\xa9", b"\xe9", 1) if bad is None else bad)
    assert report(capsys, RATE, "--xcheck", str(path)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"{path} {message}",
                "rank": None,
                "details": [],
            }
        },
    )


def test_report_xcheck_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record given as a document or a file that is not JSON is a validation error,
    and a missing file a usage error, each found before any record loads."""
    missing_record = str(tmp_path / "no-record.json")
    code, doc = report(capsys, missing_record, "--xcheck", RATE)
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["message"].startswith(
        f"invalid cross-check {RATE}: schema: Field required; case: Field required; "
    )
    missing = str(tmp_path / "missing.json")
    code, doc = report(capsys, missing_record, "--xcheck", missing)
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "usage",
        f"cannot read {missing}: No such file or directory (ENOENT)",
    )
    garbled = tmp_path / "garbled.json"
    garbled.write_text("nope", encoding="utf-8")
    code, doc = report(capsys, missing_record, "--xcheck", str(garbled))
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"{garbled} is not valid JSON: Expecting value: line 1 column 1 (char 0)",
    )


def sqlite_record(second: int, journal: str) -> RunRecord:
    """A record of `swarm.sqlite` version 3 on xfs from the fixture's build,
    with a promised check, so the page draws its POSIX section."""
    record = make_record(
        make_phase([(0, SECOND, 0, 10)], name="txn"),
        scenario="swarm.sqlite",
        params={**CELL, "journal": journal},
        run_id=f"swarm.sqlite-20261110T1000{second:02d}Z-00000000",
        fs_type="xfs",
        semantics=[
            SemanticsCheck(
                property="fcntl_exclusion",
                promised=True,
                checked=10,
                violations=0,
                example=None,
            )
        ],
    )
    tool = record.tool.model_copy(update={"source_digest": "3f1c9a20b7d4"})
    return record.model_copy(update={"scenario_version": 3, "tool": tool})


def test_xchecks_section() -> None:
    """The section follows POSIX and precedes the issues, which link its finding
    to it. The Sections menu links it, and the top bar does not. Each document's
    badge reads its verdict, green for a control that ended out of band and red
    for an A/A run that did not pass, a compare row counts the cells it covers
    with an ok record, and the rebuild command names --xcheck. The toggle's
    table gives each document's tool and build, with `-` or `missing` for what
    the document lacks."""
    failed = sqlite_record(2, "wal").model_copy(
        update={
            "params": {**CELL, "txns_per_rank": 4000},
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
        }
    )
    records = [sqlite_record(0, "wal"), sqlite_record(1, "delete"), failed]
    given = documents()
    given["missing.json"] = given["missing.json"].model_copy(
        update={"source_digest": None, "params": {}}
    )
    summary = build_summary(records, xchecks=given)
    html = render_evidence(summary)
    ids = re.findall(r'<section id="([^"]+)">', html)
    assert ids[:4] == ["decision", "posix", "xchecks", "issues"]
    bar, menu = html.split("</nav>")[0], html.split("</nav>")[1].split("</header>")[0]
    assert re.findall(r'<a href="(#[^"]+)">[^<]*</a>', bar) == [
        "#decision",
        "#posix",
        "#issues",
        "#evidence",
        "#provenance",
    ]
    assert re.findall(r'<a href="(#[^"]+)">([^<]*)</a>', menu)[1:4] == [
        ("#posix", "POSIX semantics by mount"),
        ("#xchecks", "Independent cross-checks"),
        ("#issues", "Issues and missing evidence"),
    ]
    section = html.split('<section id="xchecks">')[1].split("</section>")[0]
    assert re.findall(r'<span class="badge ([a-z]+)">([^<]*)</span>', section) == [
        ("fail", "✗ out_of_band"),
        ("fail", "✗ inconclusive"),
        ("inconclusive", "? inconclusive"),
        ("warn", "~ below_floor"),
        ("na", "– not_run"),
        ("pass", "✓ pass"),
        ("pass", "✓ out_of_band"),
    ]
    wal = next(r.cell for r in summary.runs if r.params["journal"] == "wal")
    covers = re.findall(r"<td>(-|<span title=\"[^\"]*\">\d+</span>)</td></tr>", section)
    assert covers == [
        '<span title="">0</span>',
        "-",
        '<span title="">0</span>',
        '<span title="">0</span>',
        '<span title="">0</span>',
        f'<span title="{wal}">1</span>',
        "-",
    ]
    assert "(control: expected)" in section and "(A/A: FAILED)" in section
    toggle = section.split("<details><summary>Each document's tool and build")[1]
    tools = [re.findall(r"<td>([^<]*)</td>", row) for row in toggle.split("<tr>")[2:]]
    statistic = "mean time of one committed transaction"
    assert [tools[4], tools[5]] == [
        [
            *("swarm.sqlite/private-wal", "tmpfs", "compare", statistic),
            *("-", "public domain", "missing", "-", "-", "missing.json"),
        ],
        [
            *("swarm.sqlite/private-wal", "xfs", "compare", statistic),
            *("9c1e5a079c1e", "public domain", "host", "3f1c9a20b7d4"),
            *("journal=wal, share=private", "pass.json"),
        ],
    ]
    issues = html.split('<section id="issues">')[1].split("</section>")[0]
    assert 'href="#xchecks"' in issues
    assert "prism report RECORDS... [--plan PLAN] --xcheck FILE... " in html


def test_xchecks_section_covers_one_world() -> None:
    """The evidence page counts a compare row's cells of its own ranks and nodes
    only, so a passing document of 1 rank covers no cell of 8 ranks on 4
    nodes, and one of 8 ranks on 4 nodes covers it."""
    record = sqlite_record(0, "wal")
    ranks = record.ranks.model_copy(update={"world_size": 8, "num_nodes": 4})
    record = record.model_copy(update={"ranks": ranks})
    given = {"one.json": document(), "eight.json": document(world_size=8, num_nodes=4)}
    summary = build_summary([record], xchecks=given)
    assert (summary.runs[0].world_size, summary.runs[0].num_nodes) == (8, 4)
    section = render_evidence(summary).split('<section id="xchecks">')[1]
    covers = re.findall(r"<td>(<span title=\"[^\"]*\">\d+</span>)</td></tr>", section)
    cell = summary.runs[0].cell
    assert covers == ['<span title="">0</span>', f'<span title="{cell}">1</span>']
