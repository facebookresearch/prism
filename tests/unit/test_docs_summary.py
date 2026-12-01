# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""docs/summary.md lists every numeric column of every summary table and calls the
`pass` column a neighbor pass, names every metric of a result on a cell's
records, lists each table's columns in the order of its CSV header, gives the
issues register one row per finding kind with its severity, and
`prism schema summary` prints schemas/summary.v5.json."""

import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest

from prism_bench.cli import main
from prism_bench.export import write_csv
from prism_bench.plan.evaluate import CellMetric
from prism_bench.summary import FINDINGS, FindingKind, build_summary

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DOCS = PACKAGE_ROOT / "docs"
SCHEMA = PACKAGE_ROOT / "schemas" / "summary.v5.json"


def _branches(node: dict[str, Any]) -> list[dict[str, Any]]:
    return [node, *node.get("anyOf", [])]


def numeric_columns(schema: dict[str, Any]) -> dict[str, set[str]]:
    """Return, per table, the CSV columns of its integer and number properties,
    an `Aggregate` property giving `<name>.median`, `.min`, and `.max`."""
    defs = schema["$defs"]

    def ref(node: dict[str, Any]) -> str | None:
        refs = [b["$ref"] for b in _branches(node) if "$ref" in b]
        return refs[0].rsplit("/", 1)[-1] if refs else None

    def numeric(node: dict[str, Any]) -> bool:
        types = {b.get("type") for b in _branches(node)}
        types |= {b.get("items", {}).get("type") for b in _branches(node)}
        return bool(types & {"integer", "number"})

    tables = {}
    for table, prop in schema["properties"].items():
        model = ref(prop.get("items", {}))
        if prop.get("type") != "array" or model is None:
            continue
        columns = set()
        for name, node in defs[model]["properties"].items():
            if ref(node) == "Aggregate":
                columns |= {
                    f"{name}.{part}" for part in defs["Aggregate"]["properties"]
                }
            elif numeric(node):
                columns.add(name)
        tables[table] = columns
    return tables


def documented_columns(text: str) -> dict[str, set[str]]:
    """Return, per `##` section of docs/summary.md, the columns its `- \\`name\\``
    lines name."""
    sections = re.split(r"^## `?(\w+)`?\n", text, flags=re.MULTILINE)[1:]
    columns = {}
    for heading, body in zip(sections[::2], sections[1::2]):
        lines = re.findall(r"^- ((?:`[\w.]+`, )*`[\w.]+`),", body, re.MULTILINE)
        columns[heading] = {c for line in lines for c in re.findall(r"[\w.]+", line)}
    return columns


def test_every_numeric_column_documented() -> None:
    expected = numeric_columns(json.loads(SCHEMA.read_text()))
    assert len(expected) == 33
    assert {"world_size", "repeat", "latency_p99_ns.max", "observed"} <= set().union(
        *expected.values()
    )
    documented = documented_columns((DOCS / "summary.md").read_text())
    missing = {
        table: sorted(columns - documented[table] - documented["Keys"])
        for table, columns in expected.items()
    }
    assert missing == {table: [] for table in expected}


def ordered_columns(text: str) -> dict[str, list[str]]:
    """Return, per `##` section of docs/summary.md, the columns its `- \\`name\\``
    lines name, in page order. A line names one column, a comma list of them, or
    two joined by `and`, then a comma."""
    sections = re.split(r"^## `?(\w+)`?\n", text, flags=re.MULTILINE)[1:]
    names = r"^- ((?:`[\w.]+`(?:, | and ))*`[\w.]+`),"
    return {
        heading: [
            c
            for line in re.findall(names, body, re.MULTILINE)
            for c in re.findall(r"`([\w.]+)`", line)
        ]
        for heading, body in zip(sections[::2], sections[1::2])
    }


def test_columns_in_csv_header_order(tmp_path: Path) -> None:
    """The page promises that a CSV header lists the columns in the page's order.
    Each table's own lines name its columns in the order the header holds them,
    and every header column is on its lines, among the record keys, or, for
    `cells`, which takes `rate_kind` and `direction` as in `phases`, on the
    `phases` lines."""
    write_csv(build_summary([]), tmp_path)
    documented = ordered_columns((DOCS / "summary.md").read_text())
    keys = set(documented["Keys"])
    headers = {
        path.stem: path.read_text().splitlines()[0].split(",")
        for path in sorted((tmp_path / "csv").glob("*.csv"))
    }
    assert len(headers) == 33
    assert headers["comparisons"][5:12] == [
        "baseline_median",
        "target_median",
        "ratio",
        "baseline_min",
        "baseline_max",
        "target_min",
        "target_max",
    ]
    order = {
        table: [c for c in header if c in documented[table]]
        for table, header in headers.items()
    }
    assert order == {table: documented[table] for table in headers}
    elsewhere = {table: keys for table in headers}
    elsewhere["cells"] = keys | set(documented["phases"])
    undocumented = {
        table: [
            c
            for c in header
            if c not in documented[table] and c not in elsewhere[table]
        ]
        for table, header in headers.items()
    }
    assert undocumented == {table: [] for table in headers}


def test_schema_command_prints_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema", "summary"]) == 0
    assert capsys.readouterr().out == SCHEMA.read_text()


def test_pass_column_is_the_neighbor_pass() -> None:
    """The phases and cells column `pass` holds a neighbor pass, and the page also
    uses `pass` for a verdict, so its line tells the two apart."""
    text = (DOCS / "summary.md").read_text()
    lines = [line for line in text.splitlines() if line.startswith("- `pass`, text.")]
    assert len(lines) == 1
    assert "neighbor pass" in lines[0] and "not the verdict" in lines[0]


def test_criteria_metric_lists_every_cell_metric() -> None:
    """The `criteria` table of docs/summary.md and docs/qualification.md name
    every metric that `evaluate` gives a result on a cell's records, `verify`
    included, which a run whose records failed with `verify_mismatch` emits, and
    the `campaign` result that `prism report --campaign` adds, which
    docs/remote.md describes."""
    assert get_args(CellMetric) == (
        "records",
        "semantics",
        "verify",
        "survivorship",
        "campaign",
    )
    lines = (DOCS / "summary.md").read_text().splitlines()
    start = lines.index("## `criteria`") + 1
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("## "))
    section = lines[start:end]
    rows = {line.split("`")[1]: line for line in section if line.startswith("- `")}
    listed = re.findall(r"`(\w+)`", rows["metric"].split("criterion metric", 1)[1])
    assert listed[:4] == list(get_args(CellMetric))[:4]
    assert "campaign" in listed
    phase = re.findall(r"`(\w+)`", rows["phase"].split("empty for", 1)[1])
    assert phase == list(get_args(CellMetric))
    qualification = (DOCS / "qualification.md").read_text()
    assert [m for m in get_args(CellMetric) if f"metric `{m}`" in qualification] == [
        "records",
        "semantics",
        "verify",
        "survivorship",
    ]


def test_findings_table_lists_every_kind_with_its_severity() -> None:
    """The `findings` section of docs/summary.md has one row per `FindingKind`, in
    its order, each with the severity that `FINDINGS` gives the kind."""
    text = (DOCS / "summary.md").read_text()
    section = text.split("\n## `findings`\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \| (\w+) \|", section, re.MULTILINE)
    assert rows == [(kind, FINDINGS[kind][0]) for kind in get_args(FindingKind)]
