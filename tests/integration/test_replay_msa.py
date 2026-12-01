# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/fidelity/replay_msa.py` under the real mini-swe-agent 2.4.6 that
`PRISM_TEST_HARNESS_PYTHON` names: a short plan ends `Submitted` with each command's
exit code and output, unchanged by the caller's `MSWEA_` variables and a harness config
under HOME, neither of which reaches the children, and a long one ends `TimeExceeded`
at its deadline. Also `setup_harness.sh`'s usage errors and its refusal of a venv on
the target's mount."""

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from support.ranks import HANG_S

pytestmark = pytest.mark.integration

FIDELITY = Path(__file__).resolve().parents[2] / "tools" / "fidelity"
HARNESS = os.environ.get("PRISM_TEST_HARNESS_PYTHON")
needs_harness = pytest.mark.skipif(
    HARNESS is None, reason="PRISM_TEST_HARNESS_PYTHON is not set"
)


def replay(
    tmp_path: Path, turns: list[dict[str, Any]], duration_s: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replay `turns` as agent 0 in a workspace that holds one file `f.txt`, release
    it the way the driver does, and return its command records and its last line."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "f.txt").write_text("f\n")
    release = tmp_path / "go"
    os.mkfifo(release)
    ready = tmp_path / "ready.0"
    results = tmp_path / "a0.jsonl"
    plan = {
        "agent": 0,
        "workspace": str(workspace),
        "duration_s": duration_s,
        "timeout_s": 30,
        "release": str(release),
        "ready": str(ready),
        "results": str(results),
        "turns": turns,
    }
    (tmp_path / "a0.json").write_text(json.dumps(plan))
    # A harness config with a key and a call limit that would end the replay after
    # its first model call, both of which the replay must ignore.
    config = tmp_path / ".config" / "mini-swe-agent"
    config.mkdir(parents=True)
    (config / ".env").write_text("FROM_HARNESS_CONFIG=1\n")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "MSWEA_GLOBAL_CALL_LIMIT": "1",
    }
    argv = [
        str(HARNESS),
        "-I",
        str(FIDELITY / "replay_msa.py"),
        str(tmp_path / "a0.json"),
    ]
    writer = os.open(release, os.O_RDWR)
    with subprocess.Popen(argv, env=env) as proc:
        deadline = time.monotonic() + HANG_S
        while not ready.exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        os.close(writer)
        assert proc.wait(timeout=HANG_S) == 0
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    return lines[:-1], lines[-1]


def turn(t: int, think_ns: int, cls: str, command: str) -> dict[str, Any]:
    return {
        "turn": t,
        "think_ns": think_ns,
        "calls": [{"cls": cls, "command": command}],
    }


@needs_harness
def test_real_harness_three_turns(tmp_path: Path) -> None:
    turns = [
        turn(0, 10**7, "view", "printf 'a\\n'"),
        turn(1, 10**7, "find", "ls"),
        turn(2, 10**7, "other", "printenv FROM_HARNESS_CONFIG MSWEA_SILENT_STARTUP"),
    ]
    records, last = replay(tmp_path, turns, 60)
    assert [(r["turn"], r["cls"], r["rc"], r["out"]) for r in records] == [
        (0, "view", 0, "a\n"),
        (1, "find", 0, "f.txt\n"),
        (2, "other", 1, ""),
        (-1, "submit", None, None),
    ]
    assert all(r["start_ns"] >= 10**7 and r["wall_ns"] > 0 for r in records)
    assert (last["agent"], last["end"], last["commands"]) == (0, "Submitted", 4)


@needs_harness
def test_real_harness_stonewall(tmp_path: Path) -> None:
    turns = [turn(t, 10**8, "other", "true") for t in range(500)]
    records, last = replay(tmp_path, turns, 2)
    assert last["end"] == "TimeExceeded"
    assert all(r["start_ns"] < 2 * 10**9 for r in records)
    assert 10 <= len(records) <= 21


@pytest.mark.parametrize("args", [[], ["--wheelhouse"], ["--bogus", "x"]])
def test_setup_usage_errors(tmp_path: Path, args: list[str]) -> None:
    venv = tmp_path / "msa"
    argv = [str(FIDELITY / "setup_harness.sh")]
    if args:
        argv += [str(venv), *args]
    result = subprocess.run(argv, check=False, capture_output=True, text=True)
    assert result.returncode == 2
    assert result.stderr == (
        "usage: setup_harness.sh DIR [--wheelhouse WH] [--not-on PATH]...\n"
    )
    assert not venv.exists()


def test_setup_refuses_a_venv_on_the_target(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    venv = tmp_path / "harness" / "msa"
    setup = str(FIDELITY / "setup_harness.sh")
    # An empty wheelhouse keeps a script that failed to refuse off the network.
    argv = [setup, str(venv), "--wheelhouse", str(tmp_path), "--not-on", str(target)]
    result = subprocess.run(argv, check=False, capture_output=True, text=True)
    mount = subprocess.run(
        ["findmnt", "-n", "-r", "-o", "TARGET,FSTYPE", "--target", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert result.returncode == 2
    assert result.stderr == (
        f"setup_harness.sh: {venv} is on the target filesystem ({mount[1]} {mount[0]});"
        " put the harness on node-local storage\n"
    )
    assert not (tmp_path / "harness").exists()
