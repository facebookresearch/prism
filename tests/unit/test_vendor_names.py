# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Product code and docs name no storage vendor or computing site (REVIEW I1 and
B4): none of the names below appears in src/, docs/, README.md, or AGENTS.md."""

import re
from pathlib import Path
from typing import cast

import pytest
from leakscan import scan

ROOT = Path(__file__).resolve().parents[2]
# "VAST" matches in capitals only, since "vast" is an English word. The word
# boundaries keep a filesystem type such as `wekafs`, a mount class, allowed.
VENDORS = [
    re.compile(r"\bVAST\b"),
    re.compile(
        r"\b(weka|ddn|netapp|hammerspace|qumulo|panasas|isilon|pure ?storage)\b",
        re.IGNORECASE,
    ),
]

# Public computing sites and their centers. The match is case-sensitive, so the
# English words among them, such as "frontier", match only as names.
SITES = [
    re.compile(
        r"\b(Perlmutter|Frontier|Frontera|Fugaku|Aurora|Polaris|Stampede\d?|"
        r"JUWELS|LUMI|ARCHER2|Piz Daint|El Capitan|NERSC|OLCF|ALCF|TACC|CSCS)\b"
    ),
]


def _hits(patterns: list[re.Pattern[str]]) -> list[str]:
    hits = []
    for tree in ("src", "docs"):
        found = cast(list[dict[str, object]], scan(ROOT / tree, patterns)["hits"])
        hits += [f"{tree}/{hit['path']}:{hit['line']}" for hit in found]
    for name in ("README.md", "AGENTS.md"):
        lines = (ROOT / name).read_text().split("\n")
        hits += [
            f"{name}:{number}"
            for number, line in enumerate(lines, start=1)
            if any(p.search(line) for p in patterns)
        ]
    return hits


@pytest.mark.integration
def test_no_vendor_names() -> None:
    """The case-insensitive vendor pattern reads the 21 MB of text under src/ and
    docs/ in about 1 s on a quiet host and 2 to 3 s on CI, so this runs with the
    integration tests."""
    assert _hits(VENDORS) == []


def test_no_site_names() -> None:
    assert _hits(SITES) == []
