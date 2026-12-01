# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`judge_attempts`, which judges the records of attempts of one plan job with
`prism report --plan` and returns what its JSON report, its text report, and
its `summary.json` say, and `untimed`, which leaves three finding kinds out of a
list."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from prism_bench.cli import main
from prism_bench.plan import QualificationPlan, expand


class Judged(NamedTuple):
    """What `prism report --plan` said of a job's attempts: the exit code and
    verdict of its JSON report, each criterion as `(metric, verdict, reason)`,
    the last line of its text report, and the kinds of `summary.json`'s
    findings."""

    code: int
    verdict: str
    criteria: list[tuple[str, str, str | None]]
    text_verdict: str
    findings: list[str]


def untimed(findings: list[str]) -> list[str]:
    """Return `findings` without `slow op`, `degraded timing`, and `imbalanced`."""
    timed = ("slow op", "degraded timing", "imbalanced")
    return [kind for kind in findings if kind not in timed]


def judge_attempts(
    root: Path,
    scenario: str,
    ranks: int,
    params: Mapping[str, Any],
    records: list[Path],
    capsys: pytest.CaptureFixture[str],
) -> Judged:
    """Write a plan of one job of `scenario` on `ranks` ranks with `params` and no
    criteria under `root`, give each of `records`, each the record of one attempt
    of that job, the job's id, and judge them with `prism report --plan`."""
    plan = {
        "schema": "prism.plan/v1",
        "name": "attempts",
        "intent": "judge every attempt of one job",
        "targets": {"target": str(root)},
        "jobs": [
            {
                "name": "job",
                "scenario": scenario,
                "target": "target",
                "ranks": ranks,
                "params": dict(params),
            }
        ],
    }
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan))
    [planned] = expand(QualificationPlan.model_validate(plan))
    runs = []
    for i, path in enumerate(records):
        kept = root / f"attempt-{i}.json"
        record = json.loads(path.read_text())
        kept.write_text(json.dumps({**record, "job_id": planned.spec.job_id}))
        runs.append(str(kept))
    capsys.readouterr()
    out = root / "report"
    code = main(
        ["report", *runs, "--plan", str(plan_path), "--out", str(out), "--json"]
    )
    report = json.loads(capsys.readouterr().out)
    main(["report", *runs, "--plan", str(plan_path)])
    text = capsys.readouterr().out.strip().splitlines()[-1]
    summary = json.loads((out / "summary.json").read_text())
    return Judged(
        code,
        report["verdict"],
        [(c["metric"], c["verdict"], c["reason"]) for c in report["criteria"]],
        text,
        sorted(f["kind"] for f in summary["findings"]),
    )
