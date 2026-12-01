# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The one-node controls of `examples/plans/posix-semantics.yaml`, shrunk to 2 ranks
and a few seconds, run on the ext4 bed through `prism launch` and `prism run --job`,
and `prism report --plan` passes them with every promised property held."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from prism_bench.plan.expand import expand, load_plan

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
PRISM = [sys.executable, "-m", "prism_bench"]
SHORT: dict[str, dict[str, object]] = {
    "coord.visibility": {"duration_s": None, "rounds": 20},
    "coord.append": {"records_per_rank": 1000},
    "swarm.state": {"duration_s": 2},
    "swarm.board": {"duration_s": 2, "flushes": 20},
}


def test_one_node_controls_pass_on_ext4(ext4: Path, tmp_path: Path) -> None:
    doc = yaml.safe_load((ROOT / "examples/plans/posix-semantics.yaml").read_text())
    doc["targets"]["shared"] = str(ext4)
    doc["defaults"]["repeat"] = 1
    doc["jobs"] = [
        {**job, "ranks": 2, "params": {**job["params"], **SHORT[job["scenario"]]}}
        for job in doc["jobs"]
        if job["name"].endswith(("-same-node", "-one-node"))
    ]
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    for planned in expand(load_plan(plan)):
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", "2", "--", *PRISM, "run"]
        argv += [planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        assert proc.returncode == 0, proc.stderr.decode()

    records = sorted(out.glob("*.json"))
    assert len(records) == 6
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()
    report = json.loads(proc.stdout)
    assert report["verdict"] == "pass"
    checks: dict[str, set[tuple[str, bool, int]]] = {}
    for r in report["records"]:
        found = {
            (s["property"], s["promised"], s["violations"]) for s in r["semantics"]
        }
        checks.setdefault(r["scenario"], set()).update(found)
    assert checks == {
        "coord.append": {("append_atomic", True, 0)},
        "coord.visibility": {("visible_within_timeout", False, 0)},
        "swarm.board": {
            ("append_atomic", True, 0),
            ("close_to_open", True, 0),
            ("visible_within_timeout", False, 0),
        },
        "swarm.state": {
            ("close_to_open", True, 0),
            ("link_exclusive", True, 0),
            ("no_estale", True, 0),
        },
    }
