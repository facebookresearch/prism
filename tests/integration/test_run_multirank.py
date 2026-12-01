# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism run` across subprocess ranks started by `prism launch`: a failure
on one rank ends every rank with exit 4 and one `failed` record naming that rank.
This also holds when rank 0 has run out of file descriptors."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from support.ranks import HANG_S

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]


def test_failure_on_rank_2_of_4(tmp_path: Path) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "4", "--", sys.executable, "-m", "prism_bench", "run"]
        + ["selftest.sleep", "--target", str(target), "--set", "fail_rank=2"]
        + ["--out", str(out)],
        check=False,
        capture_output=True,
        text=True,
        timeout=HANG_S,
    )
    exits = re.findall(r"^rank=(\d) exit=(\d+) ", proc.stderr, re.MULTILINE)
    assert (proc.returncode, sorted(exits)) == (4, [(str(r), "4") for r in range(4)])
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "scenario_error",
            "message": "selftest.sleep fails as fail_rank asks",
            "rank": 2,
            "capability": None,
        },
    )
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    ("limit_command", "extra_args"),
    [
        pytest.param(
            'if [ "$PRISM_RANK" = 0 ]; then ulimit -Sn 60 || exit; fi',
            (),
            id="rank0_alone",
        ),
        pytest.param(
            "ulimit -Sn 128 || exit",
            ("--set", "keys=150"),
            id="every_rank",
        ),
    ],
)
def test_rank0_records_its_descriptor_exhaustion(
    tmp_path: Path, limit_command: str, extra_args: tuple[str, ...]
) -> None:
    """Run `swarm.state` on three ranks with a low soft descriptor limit on
    rank 0 or on all ranks. Rank 0 runs out of descriptors in setup, agrees on
    its failure with every rank, and writes the record."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    rank_logs = tmp_path / "stderr"
    rank_logs.mkdir()
    script = f'log_dir=$1; shift; {limit_command}; exec "$@" 2>"$log_dir/$PRISM_RANK"'
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "3", "--", "sh", "-c", script, "sh", str(rank_logs)]
        + [sys.executable, "-m", "prism_bench", "run", "swarm.state"]
        + ["--target", str(target), "--set", "placement=same_node", *extra_args]
        + ["--out", str(out)],
        check=False,
        capture_output=True,
        text=True,
        timeout=HANG_S,
    )
    stderr = "\n".join(
        [proc.stderr, *(path.read_text() for path in sorted(rank_logs.iterdir()))]
    )
    exits = re.findall(r"^rank=(\d) exit=(\d+) ", proc.stderr, re.MULTILINE)
    assert (proc.returncode, sorted(exits)) == (
        4,
        [("0", "4"), ("1", "4"), ("2", "4")],
    ), stderr
    records = list(out.glob("*.json"))
    assert len(records) == 1, stderr

    rank0_stderr = (rank_logs / "0").read_text(encoding="utf-8").splitlines()
    wrote = f"prism: rank 0 wrote the record {records[0]}"
    assert wrote in rank0_stderr
    assert rank0_stderr.index(wrote) < rank0_stderr.index(
        "prism: rank 0 teardown start"
    )

    record = json.loads(records[0].read_text(encoding="utf-8"))
    error = record["error"]
    assert (record["status"], error["kind"], error["rank"]) == (
        "failed",
        "scenario_error",
        0,
    )
    failure = re.match(
        r"^\[Errno 24\] Too many open files: '[^\n]+/state/k[0-9]{5}\.lock'"
        r"; EMFILE: the client ran out of file descriptors, a client limit and not a storage error"
        r"; raise RLIMIT_NOFILE or fs\.file-max",
        error["message"],
    )
    assert failure is not None, error["message"]
    clause = failure.group()
    assert error["message"] == clause

    errors = re.findall(r"^prism: error: (.*)$", stderr, re.MULTILINE)
    assert len(errors) == 3, stderr
    assert all(message.startswith(clause) for message in errors), stderr
    assert list(target.iterdir()) == []
