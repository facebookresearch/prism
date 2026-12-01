# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The metrics and timing docs run as doctests, docs/metrics.md has a heading for
every `PhaseResult` and `LatencySummary` field, and every name in
docs/metrics-guide.md exists in the record, summary, or selfcheck output."""

import dataclasses
import doctest
import json
import re
from pathlib import Path
from typing import Any

from prism_bench.selfcheck import (
    ORDERS,
    ROUNDS,
    Check,
    Sample,
    SelfcheckReport,
    Tool,
    declared_shapes,
)
from prism_bench.stats import LatencySummary, PhaseResult

DOCS = Path(__file__).resolve().parents[2] / "docs"
SCHEMAS = DOCS.parent / "schemas"
GUIDE = DOCS / "metrics-guide.md"
NAME_COLUMNS = ("metric", "read first", "property")


def test_docs_contract() -> None:
    metrics = doctest.testfile(str(DOCS / "metrics.md"), module_relative=False)
    assert metrics.failed == 0
    assert metrics.attempted >= 12
    timing = doctest.testfile(str(DOCS / "timing-protocol.md"), module_relative=False)
    assert timing.failed == 0

    text = (DOCS / "metrics.md").read_text()
    headings = set(re.findall(r"^#+ `?(\w+)`?$", text, re.MULTILINE))
    fields = dataclasses.fields(PhaseResult) + dataclasses.fields(LatencySummary)
    assert {f.name for f in fields} - headings == set()


def guide_names(text: str) -> dict[str, set[str]]:
    """Return, per column of `NAME_COLUMNS`, the backticked names in that column of
    every table in `text`."""
    names: dict[str, set[str]] = {column: set() for column in NAME_COLUMNS}
    header: list[str] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            header = []
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not header:
            header = cells
        elif not set(cells[0]) <= {"-", " "}:
            for column, cell in zip(header, cells):
                if column in names:
                    names[column] |= set(re.findall(r"`([^`]+)`", cell))
    return names


def schema_paths(node: dict[str, Any], defs: dict[str, Any], prefix: str) -> set[str]:
    """Return every field path under `node`, as `phases[].latency.p99_ns`, following
    `$ref`, `anyOf`, array `items` as `[]`, and map `additionalProperties`."""
    if "$ref" in node:
        node = defs[node["$ref"].rsplit("/", 1)[-1]]
    paths = {prefix}
    for branch in node.get("anyOf", []):
        paths |= schema_paths(branch, defs, prefix)
    for key, suffix in (("items", "[]"), ("additionalProperties", "")):
        if isinstance(node.get(key), dict):
            paths |= schema_paths(node[key], defs, prefix + suffix)
    for name, prop in node.get("properties", {}).items():
        paths |= schema_paths(prop, defs, f"{prefix}.{name}".lstrip("."))
    return paths


def json_paths(value: Any, prefix: str) -> set[str]:
    """Return every key path of a JSON document, list items as `[]`."""
    paths = {prefix}
    if isinstance(value, dict):
        for key, item in value.items():
            paths |= json_paths(item, f"{prefix}.{key}".lstrip("."))
    elif isinstance(value, list):
        for item in value:
            paths |= json_paths(item, prefix + "[]")
    return paths


def selfcheck_document() -> dict[str, Any]:
    """Return the `prism selfcheck --json` document of a run whose tools all tied."""
    sample = Sample(bps=1.0, t_start_s=0.0, wall_ns=1, client=None)
    samples: dict[Tool, tuple[Sample, ...]] = {
        tool: (sample,) * ROUNDS for tool in ("prism", "fio", "dd")
    }
    order = tuple(ORDERS[i % len(ORDERS)] for i in range(ROUNDS))
    shapes = declared_shapes(1)
    checks = (
        Check("write", 1, order, samples, shapes["write"]),
        Check("read", 1, order, samples, shapes["read"]),
    )
    return SelfcheckReport("target", 1, checks).to_json()


def test_guide_names_exist() -> None:
    names = guide_names(GUIDE.read_text())
    record = json.loads((SCHEMAS / "record.v2.json").read_text())
    summary = json.loads((SCHEMAS / "summary.v5.json").read_text())
    paths = (
        schema_paths(record, record["$defs"], "")
        | schema_paths(summary, summary["$defs"], "")
        | json_paths(selfcheck_document(), "")
    )
    fields = names["metric"] | names["read first"]
    # A phase field, a record field, a summary column, and a selfcheck key.
    assert {"latency.p99_ns", "client_idle", "nodes[].vs_median"} <= fields
    assert "checks[].rel_diff_fio" in fields
    # A name may leave out a path's leading parts, as `latency.p99_ns` does `phases[]`.
    tails = {p.split(".", i)[-1] for p in paths for i in range(p.count(".") + 1)}
    assert sorted(fields - tails) == []

    properties = record["$defs"]["SemanticsCheck"]["properties"]["property"]["enum"]
    assert "close_to_open" in names["property"]
    assert sorted(names["property"] - set(properties)) == []
