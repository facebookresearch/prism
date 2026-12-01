# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every step of the check job in `.github/workflows/ci.yml` runs a line of the first
bash block under How to test in AGENTS.md, and every line of that block runs in some
job of the workflow."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_how_to_test_lists_every_check_job_command() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    steps = [
        (job, step.get("name", step["run"]), set(step["run"].splitlines()))
        for job, spec in workflow["jobs"].items()
        for step in spec["steps"]
        if "run" in step
    ]
    section = (ROOT / "AGENTS.md").read_text().split("\n## How to test\n", 1)[1]
    block = section.split("```bash\n", 1)[1].split("\n```", 1)[0].splitlines()
    unlisted = [
        name for job, name, lines in steps if job == "check" and not lines & set(block)
    ]
    unrun = [line for line in block if not any(line in lines for _, _, lines in steps)]
    assert (unlisted, unrun) == ([], [])
