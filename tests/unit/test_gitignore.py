# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`.gitignore` keeps out of commits what the skills, `prism run`, and the agent evals
write in a checkout, which names hosts and paths, and keeps the shipped site profiles
and every tracked file tracked."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def git(*argv: str) -> subprocess.CompletedProcess[str]:
    """Run git in ROOT without the caller's `GIT_` variables and global excludes
    file, which belong to the user rather than the repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-c", f"core.excludesFile={os.devnull}", *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module", autouse=True)
def work_tree() -> None:
    top = git("rev-parse", "--show-toplevel") if shutil.which("git") else None
    if top and top.returncode == 0 and Path(top.stdout.strip()).resolve() == ROOT:
        return
    if os.environ.get("CI"):
        pytest.fail(f"CI checks out a git work tree, and {ROOT} is not one")
    pytest.skip(f"{ROOT} is not a git work tree, so git cannot read .gitignore there")


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("sites/c1.yaml", True),
        ("sites/local.yaml", False),
        ("sites/slurm.yaml", False),
        ("selfcheck.json", True),
        ("plan.yaml", True),
        ("expand.json", True),
        ("site.yaml", True),
        ("out/jobs/89ca4e80342c/job.json", True),
        ("out/records/data.write-20261101T002852Z-556f1ea9.json", True),
        ("out/dash/index.html", True),
        ("qualify/scratch/plan.yaml", True),
        ("qualify/scratch/expand.json", True),
        ("qualify/scratch/out/records/data.read-20261101T002852Z-556f1ea9.json", True),
        ("prism-out/metadata.create-20261101T002852Z-556f1ea9.json", True),
        ("docs/prism-out/metadata.create-20261101T002852Z-556f1ea9.json", True),
        ("evals/plans/local-smoke-1.yaml", True),
        ("evals-qualify/results.json", True),
        ("prism-work/c1/answers.json", True),
        ("demo/records/data.write-20261101T002852Z-556f1ea9.json", True),
        ("work/scan/campaign.json", True),
        ("dash/scan/explorer/run.html", True),
        ("examples/plans/local-smoke.yaml", False),
        ("tests/agent_evals/qualify/team-plan.yaml", False),
    ],
)
def test_ignore_rule(path: str, ignored: bool) -> None:
    done = git("check-ignore", "--no-index", "-q", path)
    assert done.returncode in (0, 1), done.stderr
    assert (done.returncode == 0) == ignored


def test_no_tracked_file_is_ignored() -> None:
    done = git("ls-files", "-ci", "--exclude-per-directory=.gitignore")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
