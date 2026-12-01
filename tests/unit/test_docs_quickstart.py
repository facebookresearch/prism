# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""docs/quickstart.md shows the exact lines that `jq -c` prints for the first two
scenario names of `prism list --json`, the keys of its first entry, the phases of
`prism describe selftest.sleep --json`, and the record keys of `prism schema record`.
It also shows the exact error document and exit code of `prism list --bogus --json`.
The page creates each directory it targets before the command that targets it.
The page's calibrate example shows every rank context field except `job_token`."""

import json
import re
from dataclasses import fields
from pathlib import Path

import pytest

from prism_bench.cli import json_schema, main
from prism_bench.dist.context import RankContext

PAGE = Path(__file__).resolve().parents[2] / "docs" / "quickstart.md"
COMMAND = "$ prism schema record | jq -c '.properties | keys'"
CALIBRATE = "$ prism launch --ranks 4 -- prism env --calibrate --json"


def _jq_compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def test_shown_scenario_names_match_list(capsys: pytest.CaptureFixture[str]) -> None:
    command = "$ prism list --json | jq -c '.scenarios[:2] | map(.name)'"
    lines = PAGE.read_text().splitlines()
    shown = lines[lines.index(command) + 1]
    assert main(["list", "--json"]) == 0
    scenarios = json.loads(capsys.readouterr().out)["scenarios"]
    assert shown == _jq_compact([entry["name"] for entry in scenarios[:2]])


def test_shown_entry_keys_match_list(capsys: pytest.CaptureFixture[str]) -> None:
    command = "$ prism list --json | jq -c '.scenarios[0] | keys'"
    lines = PAGE.read_text().splitlines()
    shown = lines[lines.index(command) + 1]
    assert main(["list", "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["scenarios"][0]
    assert shown == _jq_compact(sorted(entry))


def test_shown_phases_match_describe(capsys: pytest.CaptureFixture[str]) -> None:
    command = "$ prism describe selftest.sleep --json | jq -c '.phases'"
    lines = PAGE.read_text().splitlines()
    shown = lines[lines.index(command) + 1]
    assert main(["describe", "selftest.sleep", "--json"]) == 0
    phases = json.loads(capsys.readouterr().out)["phases"]
    assert shown == _jq_compact(phases)


def test_shown_usage_error_matches_list(capsys: pytest.CaptureFixture[str]) -> None:
    command = "$ prism list --bogus --json; echo rc=$?"
    lines = PAGE.read_text().splitlines()
    start = lines.index(command) + 1
    shown_error, shown_rc = lines[start : start + 2]
    rc = main(["list", "--bogus", "--json"])
    assert (shown_error, shown_rc) == (capsys.readouterr().out.strip(), f"rc={rc}")


def test_shown_calibrate_context_leaves_out_the_job_token() -> None:
    lines = PAGE.read_text().splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.startswith(CALIBRATE)]
    context = json.loads(lines[index + 1])["context"]
    assert list(context) == [
        field.name for field in fields(RankContext) if field.name != "job_token"
    ]


def test_shown_record_keys_are_the_schema_keys() -> None:
    lines = PAGE.read_text().splitlines()
    shown_line = lines[lines.index(COMMAND) + 1]
    shown = json.loads(shown_line)
    keys = sorted(json.loads(json_schema("record"))["properties"])
    assert shown == keys, (
        f"the page lacks {set(keys) - set(shown)} and adds {set(shown) - set(keys)}"
    )
    assert shown_line == _jq_compact(keys)


def test_targets_exist_before_use() -> None:
    lines = PAGE.read_text().splitlines()
    targets = [
        (i, m)
        for i, line in enumerate(lines)
        for m in re.findall(r"--target (/\S+)", line)
    ]
    assert targets
    for i, target in targets:
        made = [
            line
            for line in lines[:i]
            if line.startswith("$ mkdir -p ") and target in line.split()[3:]
        ]
        assert made, f"line {i + 1} targets {target} before any mkdir -p of it"
