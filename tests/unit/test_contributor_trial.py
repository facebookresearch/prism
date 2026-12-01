# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The contributor route works end to end: `tools/new_scenario.py` scaffolds a
scenario of a new family in a copy of the tree, whose generated docs are then
fresh, and the copy passes the gates
that read the registrations, runs the printed commands, runs the fault matrix and
a real run of the new scenario, and its `prism report --out` draws a card for it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from score import copy_source

PACKAGE = Path(__file__).resolve().parents[2]
NAME = "demo.probe"
# The test files that read a registration, a page, a fixture row, or the
# generated docs, so the scaffold's tree fails one when it misses a registration.
GATES = [
    "tests/unit/test_demo_probe.py",
    "tests/unit/test_benchmark_docs.py",
    "tests/unit/test_catalog.py",
    "tests/unit/test_chart_rules.py",
    "tests/unit/test_doc_dupes.py",
    "tests/unit/test_gen_docs.py",
    "tests/unit/test_report.py",
    "tests/unit/test_retired_words.py",
    "tests/unit/test_scenario_boundary.py",
    "tests/unit/test_scenario_contract.py",
    "tests/unit/test_smoke_params.py",
    "tests/unit/test_workload_scale.py",
    "tests/faults",
]


def _run(copy: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(copy / "src")}
    return subprocess.run(
        argv, check=False, cwd=copy, env=env, capture_output=True, text=True
    )


# Scaffolding, the gates, the fault matrix, and a two-rank run take about a minute
# of subprocesses, far over the 2 s a unit test may take.
@pytest.mark.integration
def test_scaffold_of_a_new_family_passes_every_gate(tmp_path: Path) -> None:
    copy = tmp_path / "prism"
    copy_source(PACKAGE, copy)
    scaffold = _run(copy, sys.executable, "tools/new_scenario.py", NAME, "--json")
    assert scaffold.returncode == 0, scaffold.stderr
    fresh = _run(copy, sys.executable, "tools/gen_docs.py", "--check")
    assert (fresh.returncode, fresh.stdout) == (0, '{"drifted": []}\n')
    steps = json.loads(scaffold.stdout)["next"]
    for step in steps:
        path, sep, _ = step.partition(": ")
        if sep:
            assert (copy / path).is_file(), f"next names {path}, which is missing"
    commands = [s for s in steps if s.startswith("python ")]
    assert commands == ["python tools/gen_docs.py"]
    for command in commands:
        done = _run(copy, sys.executable, *command.split()[1:])
        assert done.returncode == 0, done.stdout + done.stderr
    lint = _run(
        copy, sys.executable, "-m", "ruff", "format", "--check", "--no-cache", "."
    )
    assert lint.returncode == 0, lint.stdout
    lint = _run(copy, sys.executable, "-m", "ruff", "check", "--no-cache", ".")
    assert lint.returncode == 0, lint.stdout
    gates = _run(
        copy,
        *(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"),
        *("--basetemp", str(tmp_path / "inner"), "-m", "not integration", *GATES),
    )
    assert gates.returncode == 0, gates.stdout[-4000:]
    out = str(tmp_path / "faults")
    faults = _run(
        copy, sys.executable, "tools/fault_matrix.py", "--only", NAME, "--out", out
    )
    assert faults.returncode == 0, faults.stdout[-4000:]
    assert faults.stdout.splitlines()[-1] == "fault_matrix: 0 runs failed"
    target, records, report = (
        tmp_path / "target",
        tmp_path / "records",
        tmp_path / "out",
    )
    target.mkdir()
    prism = [sys.executable, "-m", "prism_bench"]
    rank = [*prism, "run", NAME, "--target", str(target), "--out", str(records)]
    run = _run(copy, *prism, "launch", "--ranks", "2", "--", *rank)
    assert run.returncode == 0, run.stdout + run.stderr
    [record] = records.glob("*.json")
    done = _run(copy, *prism, "report", str(record), "--out", str(report))
    assert done.returncode == 0, done.stderr
    graphs = (report / "explorer" / "graphs.html").read_text()
    assert '"card":"demo.probe:write"' in graphs
