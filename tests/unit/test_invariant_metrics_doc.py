# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Invariant 4: every numeric field of the record schema has a docs/metrics.md
heading."""

import json
import re
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def numeric_fields(node: dict[str, Any], defs: dict[str, Any], name: str) -> set[str]:
    """Return the names of the integer and number leaves under `node`, following
    `$ref`, `anyOf`, array `items`, and map `additionalProperties`."""
    if "$ref" in node:
        node = defs[node["$ref"].rsplit("/", 1)[-1]]
    found = {name} if node.get("type") in ("integer", "number") else set()
    children = [node.get(k) for k in ("items", "additionalProperties")]
    children = [c for c in children if isinstance(c, dict)]
    for branch in [*node.get("anyOf", []), *children]:
        found |= numeric_fields(branch, defs, name)
    for field, prop in node.get("properties", {}).items():
        found |= numeric_fields(prop, defs, field)
    return found


def test_every_numeric_record_field_documented() -> None:
    schema = json.loads((PACKAGE_ROOT / "schemas" / "record.v2.json").read_text())
    fields = numeric_fields(schema, schema["$defs"], "")
    # One leaf reached through each of $ref, anyOf, and items.
    assert {"residency_before_pct", "p50_ns", "duration_ns"} <= fields
    doc = (PACKAGE_ROOT / "docs" / "metrics.md").read_text()
    headings = set(re.findall(r"^#+ `?(\w+)`?$", doc, re.MULTILINE))
    assert sorted(fields - headings) == []
