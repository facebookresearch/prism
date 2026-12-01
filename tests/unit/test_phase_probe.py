# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/phase_probe.py` times whole-file writes, or with `--append` appends to one
held fd in a bare loop and in empty spans, and prints the reduced phase."""

import json
import subprocess
import sys
from pathlib import Path

import phase_probe
import pytest

PROBE = Path(__file__).resolve().parents[2] / "tools/phase_probe.py"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("flags", "name", "files"),
    [
        ([], "write", {"r0.0": 1024, "r0.1": 1024}),
        (["--append"], "append", {"r0.log": 4096}),
    ],
)
def test_probe_rows(
    tmp_path: Path, flags: list[str], name: str, files: dict[str, int]
) -> None:
    """Run as a script, since pytest-xdist's worker thread makes a fork warn. The
    script runs each rank in a process of its own, so it is an integration
    test."""
    argv = ["--target", str(tmp_path), "--ops", "2", "--size", "1KiB", "--ranks", "1"]
    done = subprocess.run(
        [sys.executable, str(PROBE), *argv, *flags],
        capture_output=True,
        check=True,
        text=True,
    )
    doc = json.loads(done.stdout)
    [row] = doc["per_rank"]
    assert (doc["name"], doc["ops"], doc["bytes"]) == (name, 2, 2048)
    assert (row["ops"], row["bytes"]) == (2, 2048)
    assert (row["bare_ns"] is None) == (flags == [])
    assert row["bare_ns"] is None or row["bare_ns"] > 0
    assert {p.name: p.stat().st_size for p in tmp_path.iterdir()} == files


@pytest.mark.integration
def test_append_writes_eventlog_records(tmp_path: Path) -> None:
    """Each append writes a record as swarm.eventlog lays one out, a 27-byte header,
    here zeros, the payload, here empty at the least size, and a newline. The
    script runs each rank in a process of its own, so it is an integration
    test."""
    argv = ["--target", str(tmp_path), "--ops", "2", "--size", "28", "--ranks", "1"]
    subprocess.run(
        [sys.executable, str(PROBE), *argv, "--append"], capture_output=True, check=True
    )
    assert (tmp_path / "r0.log").read_bytes() == (bytes(27) + b"\n") * 4


def test_append_needs_a_record(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--target", "unused", "--ops", "1", "--size", "27", "--ranks", "1"]
    with pytest.raises(SystemExit) as exit_:
        phase_probe.main([*argv, "--append"])
    assert exit_.value.code == 2
    assert capsys.readouterr().err.endswith(
        "error: --append needs a --size of at least 28, a header and a newline\n"
    )
